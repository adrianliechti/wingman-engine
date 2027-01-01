//go:build go1.25

package download

import (
	"os"
	"syscall"
)

func singleLink(f *os.File) (bool, error) {
	var info syscall.ByHandleFileInformation
	err := syscall.GetFileInformationByHandle(syscall.Handle(f.Fd()), &info)
	return info.NumberOfLinks == 1, err
}

// Share reads and renames, but deny a second writer until publication.
func lockStage(stage string) (*os.File, error) {
	path, err := syscall.UTF16PtrFromString(stage)
	if err != nil {
		return nil, err
	}
	h, err := syscall.CreateFile(path, syscall.GENERIC_WRITE, syscall.FILE_SHARE_READ|syscall.FILE_SHARE_DELETE,
		nil, syscall.OPEN_EXISTING, syscall.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(h), stage), nil
}
