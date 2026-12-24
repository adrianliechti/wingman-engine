package checkpoint

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
)

// Version 1 stores the same weight bytes used by the CPU and GPU executors.
// Names in the manifest never determine the path of a weight file.
const (
	ManifestName   = "wingman.json"
	packageVersion = 1
	shardLimit     = int64(4 << 30)
	alignment      = int64(16 << 10) // also usable for shared Metal buffers
)

type PackageInfo struct {
	Version         int      `json:"version"`
	ID              string   `json:"id"`
	Source          string   `json:"source"`
	Revision        string   `json:"revision,omitempty"`
	Bits            int      `json:"bits"`
	ExpertBits      int      `json:"expert_bits,omitempty"`
	ExpertGroupSize int      `json:"expert_group_size,omitempty"`
	Int8Groups      []string `json:"int8_groups,omitempty"`
	Table           string   `json:"table,omitempty"`
}

type manifest struct {
	PackageInfo
	Files   map[string]string `json:"files"` // SHA-256 of config, tokenizer and other assets
	Tensors []entry           `json:"tensors"`
}

type entry struct {
	Name  string `json:"name"`
	DType string `json:"dtype"` // original scalar type for affine weights
	Shape []int  `json:"shape"`
	Encoding
	Shard  int    `json:"shard"`
	Offset int64  `json:"offset"`
	Size   int64  `json:"size"`
	CRC    string `json:"crc32"`
}

// A zero Encoding keeps the original tensor, including its scalar dtype.
type Encoding struct {
	Bits  int `json:"bits,omitempty"`
	Group int `json:"group,omitempty"`
}

type storedWeight struct {
	Encoding
	checksum uint32
}

func (t Tensor) StoredBits() int {
	if t.stored == nil {
		return 0
	}
	return t.stored.Bits
}

// VerifyBytes also covers lazy readers such as vision projections.
func (t Tensor) VerifyBytes(data []byte) error {
	if t.stored != nil && (int64(len(data)) != t.Size || crc32.ChecksumIEEE(data) != t.stored.checksum) {
		return fmt.Errorf("package checksum mismatch in %s at offset %d", filepath.Base(t.File), t.Offset)
	}
	return nil
}

func shardName(index int) string { return fmt.Sprintf("weights-%05d.wm", index) }

// The content ID binds layout, per-tensor checksums and small file hashes.
// It distinguishes packages with the same precision and different assignments.
func (m manifest) id() (string, error) {
	m.ID = ""
	data, err := json.Marshal(m)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

// Recompute the expected offsets on read, so a corrupt manifest cannot
// alias tensors, traverse directories, or hand malformed strides to a kernel.
func layout(shard int, end, size int64) (int, int64) {
	if size >= 1<<20 {
		end = (end + alignment - 1) &^ (alignment - 1)
	}
	if shard == 0 || end > shardLimit-size {
		return shard + 1, 0
	}
	return shard, end
}

func (e entry) tensor() (Tensor, error) {
	t := Tensor{DType: e.DType, Shape: e.Shape, Offset: e.Offset, Size: width(e.DType)}
	if t.Size == 0 || e.Name == "" || len(e.Shape) > 16 {
		return t, errors.New("invalid package tensor")
	}
	for _, d := range e.Shape {
		if d <= 0 || t.Size > math.MaxInt64/int64(d) {
			return t, errors.New("invalid package shape")
		}
		t.Size *= int64(d)
	}
	if e.Bits != 0 {
		if !t.Packed(e.Bits) || !(e.Group == 64 || e.Bits == 4 && e.Group == 32) || t.Size/width(e.DType) > math.MaxUint32 {
			return t, errors.New("invalid affine layout")
		}
		t.Q4Group64 = e.Bits == 4 && e.Group == 64
		t.Size = t.Bytes(e.Bits)
	} else if e.Group != 0 {
		return t, errors.New("group size for unpacked tensor")
	}
	sum, err := strconv.ParseUint(e.CRC, 16, 32)
	if err != nil || len(e.CRC) != 8 || t.Size != e.Size || t.Size > math.MaxInt64-alignment {
		return t, errors.New("invalid package size or checksum")
	}
	t.stored = &storedWeight{e.Encoding, uint32(sum)}
	return t, nil
}

func openPackage(dir string) (*Snapshot, error) {
	path := filepath.Join(dir, ManifestName)
	st, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() || st.Size() > 100_000_000 {
		return nil, errors.New("invalid Wingman manifest")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("Wingman manifest: %w", err)
	}
	if m.Version != packageVersion {
		return nil, fmt.Errorf("unsupported Wingman package version %d", m.Version)
	}
	switch m.Table {
	case "", "bf16", "fp8", "int4":
	default:
		return nil, fmt.Errorf("unsupported Wingman table format %q", m.Table)
	}
	validBits := func(n int) bool { return n == 0 || n == 4 || n == 8 }
	if !validBits(m.Bits) || !validBits(m.ExpertBits) ||
		m.ExpertBits == 4 && m.ExpertGroupSize != 32 && m.ExpertGroupSize != 64 ||
		m.ExpertBits != 4 && m.ExpertGroupSize != 0 {
		return nil, errors.New("invalid Wingman package precision")
	}
	id, err := m.id()
	if err != nil || id != m.ID || len(m.Tensors) == 0 || m.Files["config.json"] == "" || m.Files["tokenizer.json"] == "" {
		return nil, errors.New("incomplete or corrupt Wingman manifest")
	}
	if err := m.verifyFiles(dir); err != nil {
		return nil, err
	}
	info := m.PackageInfo
	s := &Snapshot{Tensors: make(map[string]Tensor, len(m.Tensors)), Package: &info}
	var end int64
	var file string
	var previous string
	for i, e := range m.Tensors {
		t, err := e.tensor()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", e.Name, err)
		}
		shard, offset := layout(s.Shards, end, t.Size)
		if e.Name <= previous || e.Shard != shard || e.Offset != offset || t.Size > math.MaxInt64-s.Size {
			return nil, fmt.Errorf("invalid package order or offsets at %q", e.Name)
		}
		if shard != s.Shards {
			file = filepath.Join(dir, shardName(shard))
			st, err = os.Lstat(file)
			if err != nil {
				return nil, err
			}
			if !st.Mode().IsRegular() {
				return nil, fmt.Errorf("invalid package shard %s", file)
			}
			s.Shards = shard
		}
		end = offset + t.Size
		if end > st.Size() || (i+1 == len(m.Tensors) || m.Tensors[i+1].Shard != shard) && end != st.Size() {
			return nil, fmt.Errorf("incorrect shard length for %s", file)
		}
		t.File, t.Modified = file, st.ModTime().UnixNano()
		s.Tensors[e.Name] = t
		s.Size += t.Size
		previous = e.Name
	}
	return s, nil
}

func (m *manifest) verifyFiles(dir string) error {
	for name, want := range m.Files {
		if !slices.Contains(assetNames, name) || len(want) != 64 {
			return fmt.Errorf("invalid package asset %q", name)
		}
		path := filepath.Join(dir, name)
		st, err := os.Lstat(path)
		if err != nil {
			return err
		}
		if !st.Mode().IsRegular() {
			return fmt.Errorf("invalid asset %s", name)
		}
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		h := sha256.New()
		_, err = io.Copy(h, f)
		f.Close()
		if err != nil {
			return err
		}
		if fmt.Sprintf("%x", h.Sum(nil)) != want {
			return fmt.Errorf("package checksum mismatch for %s", name)
		}
	}
	return nil
}

// Verify streams all payloads, including optional and lazily fetched tensors.
func (s *Snapshot) Verify(ctx context.Context) error {
	if s.Package == nil {
		return errors.New("expected a Wingman package")
	}
	buf := make([]byte, 1<<20)
	for _, name := range sortedNames(s.Tensors) {
		t := s.Tensors[name]
		h := crc32.NewIEEE()
		if err := t.copyTo(ctx, h, buf); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if h.Sum32() != t.stored.checksum {
			return fmt.Errorf("package checksum mismatch for %s", name)
		}
	}
	return ctx.Err()
}

func sortedNames(tensors map[string]Tensor) []string {
	names := make([]string, 0, len(tensors))
	for k := range tensors {
		names = append(names, k)
	}
	slices.Sort(names)
	return names
}

// The list is deliberately small. In particular we never copy executable
// Python files or references to the original snapshot's weights.
var assetNames = []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "special_tokens_map.json", "LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE", "NOTICE.txt", "README.md"}

func (t Tensor) copyTo(ctx context.Context, w io.Writer, buf []byte) error {
	f, err := os.Open(t.File)
	if err != nil {
		return err
	}
	defer f.Close()
	r := io.NewSectionReader(f, t.Offset, t.Size)
	for remaining := t.Size; remaining > 0; {
		if err := ctx.Err(); err != nil {
			return err
		}
		part := buf[:min(int64(len(buf)), remaining)]
		if _, err := io.ReadFull(r, part); err != nil {
			return err
		}
		if _, err := w.Write(part); err != nil {
			return err
		}
		remaining -= int64(len(part))
	}
	return nil
}
