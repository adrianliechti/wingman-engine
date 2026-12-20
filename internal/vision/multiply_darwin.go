//go:build darwin && cgo

package vision

/*
#cgo CFLAGS: -DACCELERATE_NEW_LAPACK
#cgo LDFLAGS: -framework Accelerate
#include <Accelerate/Accelerate.h>
*/
import "C"

func multiply(dst, x, w []float32, m, n, k int) {
	C.cblas_sgemm(C.CblasRowMajor, C.CblasNoTrans, C.CblasTrans, C.int(m), C.int(n), C.int(k), 1,
		(*C.float)(&x[0]), C.int(k), (*C.float)(&w[0]), C.int(k), 0, (*C.float)(&dst[0]), C.int(n))
}
