//go:build darwin && cgo

package dense

/*
#cgo CFLAGS: -DACCELERATE_NEW_LAPACK
#cgo LDFLAGS: -framework Accelerate
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <signal.h>
#include <sys/sysctl.h>

// On SME-capable Macs a handled signal during Accelerate's matrix
// instructions can corrupt the result (Apple FB25068706). Go sends
// SIGURG for preemption. Defer asynchronous signals on this thread
// for the call, leaving synchronous faults and other threads alone.
static sigset_t wm_blas_mask(void) {
    int sme = 0;
    size_t size = sizeof(sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, NULL, 0) || !sme) return 0;
    sigset_t mask;
    sigfillset(&mask);
    sigdelset(&mask, SIGILL);
    sigdelset(&mask, SIGTRAP);
    sigdelset(&mask, SIGABRT);
    sigdelset(&mask, SIGEMT);
    sigdelset(&mask, SIGFPE);
    sigdelset(&mask, SIGBUS);
    sigdelset(&mask, SIGSEGV);
    sigdelset(&mask, SIGSYS);
    return mask;
}

static void wm_sgemm(sigset_t mask, int m, int n, int k, const float *x, const float *w, float *dst) {
    sigset_t saved;
    int masked = mask && pthread_sigmask(SIG_BLOCK, &mask, &saved) == 0;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, x, k, w, k, 0, dst, n);
    if (masked) pthread_sigmask(SIG_SETMASK, &saved, NULL);
}
*/
import "C"

var blasSignals = C.wm_blas_mask()

func Multiply(dst, x, w []float32, m, n, k int) {
	C.wm_sgemm(blasSignals, C.int(m), C.int(n), C.int(k), (*C.float)(&x[0]), (*C.float)(&w[0]), (*C.float)(&dst[0]))
}
