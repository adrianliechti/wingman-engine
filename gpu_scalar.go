//go:build cgo && kerneltest

package engine

// No public backend name matches the scalar test device.
const nativeBackend = "scalar-test"
