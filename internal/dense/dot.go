package dense

// Dot computes the inner product of a with the first len(a) elements of b.
func Dot(a, b []float32) float32 {
	var s float32
	for i, x := range a {
		s += x * b[i]
	}
	return s
}
