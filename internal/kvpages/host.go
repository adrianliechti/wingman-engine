// Package kvpages backs linear decoder histories with demand-paged memory.
package kvpages

import "os"

// Host reserves a stable virtual address range. Only the prefix currently in
// use counts against the session budget. A new conversation can return the
// discarded suffix to the OS without moving any of the retained rows.
type Host struct {
	Data []byte
	Used int
}

var PageSize = os.Getpagesize()

func Aligned(bytes, page int) int {
	return (bytes + page - 1) / page * page
}

func Reserve(bytes int) (Host, error) {
	data, err := reserve(Aligned(bytes, PageSize))
	return Host{Data: data}, err
}

func (m *Host) Resize(bytes int) {
	n := Aligned(bytes, PageSize)
	if n < m.Used && !discard(m.Data[n:m.Used]) {
		// Keep charging the old allocation if the OS couldn't reclaim it.
		return
	}
	m.Used = n
}

func (m *Host) Close() {
	release(m.Data)
	*m = Host{}
}
