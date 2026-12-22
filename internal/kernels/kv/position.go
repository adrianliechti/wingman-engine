package kv

// Slot maps an absolute token position to a linear cache or a sliding ring.
func Slot(pos, slots int) int {
	if slots > 0 {
		return pos % slots
	}
	return pos
}
