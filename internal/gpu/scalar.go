//go:build cgo && kerneltest

package gpu

// No public backend name matches the scalar test device.
const Backend = "scalar-test"
