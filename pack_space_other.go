//go:build !darwin && !linux

package engine

func checkPackSpace(string, int64) error { return nil }
