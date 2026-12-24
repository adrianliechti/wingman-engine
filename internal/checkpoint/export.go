package checkpoint

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// Export describes a standalone package before any tensor data is read.
type Export struct {
	manifest                          manifest
	source                            *Snapshot
	assets                            map[string]Tensor
	table                             string
	Shards                            int
	DataBytes, TotalBytes, TableBytes int64
	Packed                            int
}

func PlanExport(dir string, s *Snapshot, info PackageInfo, enc map[string]Encoding, table string) (*Export, error) {
	if s.Package != nil {
		return nil, errors.New("cannot repack a Wingman package")
	}
	info.Version = packageVersion
	info.ID = strings.Repeat("0", 64)
	if (info.Table != "") != (table != "") {
		return nil, errors.New("inconsistent lexical table specification")
	}
	x := &Export{source: s, table: table, assets: map[string]Tensor{}}
	x.manifest = manifest{PackageInfo: info, Files: map[string]string{}}
	for _, name := range assetNames {
		path := filepath.Join(dir, name)
		st, err := os.Stat(path)
		if os.IsNotExist(err) && (name == "tokenizer.json" || name == "tokenizer_config.json" || name == "chat_template.jinja") {
			path = filepath.Join(dir, "tokenizer-compat", name)
			st, err = os.Stat(path)
		}
		if os.IsNotExist(err) && name != "tokenizer.json" && name != "config.json" {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !st.Mode().IsRegular() {
			return nil, fmt.Errorf("invalid asset %s", path)
		}
		x.assets[name] = Tensor{File: path, Size: st.Size(), Modified: st.ModTime().UnixNano()}
		x.manifest.Files[name] = strings.Repeat("0", 64)
		x.TotalBytes += st.Size()
	}

	names := sortedNames(s.Tensors)
	if info.Table == "fp8" {
		scale := table + "weight_scale"
		if _, exists := s.Tensors[scale]; exists {
			return nil, errors.New("ngram table already has a scale")
		}
		// All shard names sort before weight_scale. Keep canonical order
		// even when other model tensors follow the embedding.
		names = append(names, scale)
		slices.Sort(names)
	}
	var end int64
	for _, name := range names {
		t := s.Tensors[name]
		e := entry{Name: name, DType: t.DType, Shape: t.Shape, Size: t.Size, Encoding: enc[name], CRC: "00000000"}
		switch {
		case info.Table == "fp8" && name == table+"weight_scale":
			e.DType, e.Shape, e.Size = "F32", []int{1}, 4
		case x.isTable(name):
			if t.DType != "BF16" || len(t.Shape) != 2 {
				return nil, fmt.Errorf("expected BF16 table shard %s", name)
			}
			switch info.Table {
			case "fp8":
				e.DType, e.Size = "F8_E4M3", t.Size/2
			case "int4":
				row := TableRowBytes4(t.Shape[1])
				if row == 0 {
					return nil, fmt.Errorf("invalid INT4 table width %d", t.Shape[1])
				}
				e.DType, e.Shape, e.Size = "U8", []int{t.Shape[0], row}, int64(t.Shape[0])*int64(row)
			}
			x.TableBytes += e.Size
		case e.Bits != 0:
			t.Q4Group64 = e.Bits == 4 && e.Group == 64
			e.Size = t.Bytes(e.Bits)
			x.Packed++
		}
		if _, err := e.tensor(); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		e.Shard, e.Offset = layout(x.Shards, end, e.Size)
		if e.Shard != x.Shards {
			x.DataBytes += end
			x.Shards = e.Shard
		}
		end = e.Offset + e.Size
		x.manifest.Tensors = append(x.manifest.Tensors, e)
	}
	x.DataBytes += end
	raw, err := json.Marshal(x.manifest)
	if err != nil {
		return nil, err
	}
	x.TotalBytes += x.DataBytes + int64(len(raw))
	return x, nil
}

func (x *Export) isTable(name string) bool {
	return x.table != "" && strings.HasPrefix(name, x.table+"shard_") && strings.HasSuffix(name, ".weight")
}

// Write takes an empty staging directory. Callers publish it only after a
// full verification. A cache miss never writes an extra copy to the cache.
func (x *Export) Write(ctx context.Context, dir, cache string, progress func(int64, int64)) error {
	buf := make([]byte, 4<<20)
	for name, t := range x.assets {
		f, err := os.OpenFile(filepath.Join(dir, name), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			return err
		}
		hash := sha256.New()
		err = t.copyTo(ctx, io.MultiWriter(f, hash), buf)
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
		x.manifest.Files[name] = fmt.Sprintf("%x", hash.Sum(nil))
	}
	var fp8 *tableEncoder
	if x.manifest.Table == "fp8" {
		var err error
		fp8, err = x.tableEncoder(ctx, buf)
		if err != nil {
			return err
		}
	}
	var done int64
	var dst *os.File
	defer func() {
		if dst != nil {
			dst.Close()
		}
	}()
	for i := range x.manifest.Tensors {
		if err := ctx.Err(); err != nil {
			return err
		}
		e := &x.manifest.Tensors[i]
		if e.Offset == 0 {
			if dst != nil {
				if err := dst.Close(); err != nil {
					return err
				}
			}
			var err error
			dst, err = os.OpenFile(filepath.Join(dir, shardName(e.Shard)), os.O_RDWR|os.O_CREATE|os.O_EXCL, 0600)
			if err != nil {
				return err
			}
		}
		if _, err := dst.Seek(e.Offset, io.SeekStart); err != nil {
			return err
		}
		t := x.source.Tensors[e.Name]
		check := crc32.NewIEEE()
		w := io.MultiWriter(dst, check)
		var err error
		switch {
		case fp8 != nil && e.Name == x.table+"weight_scale":
			err = binary.Write(w, binary.LittleEndian, fp8.scale)
		case fp8 != nil && x.isTable(e.Name):
			err = t.copyTo(ctx, fp8.writer(w), buf)
		case x.manifest.Table == "int4" && x.isTable(e.Name):
			err = t.writeTable4(ctx, w, buf)
		case e.Bits != 0:
			t.Q4Group64 = e.Bits == 4 && e.Group == 64
			err = t.writeAffine(ctx, w, e.Bits, cache, buf)
		default:
			err = t.copyTo(ctx, w, buf)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", e.Name, err)
		}
		if off, err := dst.Seek(0, io.SeekCurrent); err != nil || off != e.Offset+e.Size {
			return fmt.Errorf("incomplete tensor %s", e.Name)
		}
		e.CRC = fmt.Sprintf("%08x", check.Sum32())
		if i > 0 && e.Offset != 0 {
			prev := x.manifest.Tensors[i-1]
			done += e.Offset - prev.Offset - prev.Size
		}
		done += e.Size
		if progress != nil {
			progress(done, x.DataBytes)
		}
	}
	if err := dst.Close(); err != nil {
		return err
	}
	dst = nil
	id, err := x.manifest.id()
	if err != nil {
		return err
	}
	x.manifest.ID = id
	raw, err := json.Marshal(x.manifest)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, ManifestName), raw, 0600)
}

// Keep the existing codes-first layout. The metadata planes follow the
// codes, so only those planes and one chunk of codes need temporary memory.
func (t Tensor) writeAffine(ctx context.Context, dst io.Writer, bits int, cache string, buf []byte) error {
	if cache != "" {
		if w := t.MapCached(bits, cache); w != nil {
			defer w.Close()
			for off := 0; off < len(w.Data); off += len(buf) {
				if err := ctx.Err(); err != nil {
					return err
				}
				if _, err := dst.Write(w.Data[off:min(off+len(buf), len(w.Data))]); err != nil {
					return err
				}
			}
			return nil
		}
	}
	f, err := os.Open(t.File)
	if err != nil {
		return err
	}
	defer f.Close()
	size := int(width(t.DType))
	count := int(t.Size / int64(size))
	codeBytes := count * bits / 8
	meta := make([]byte, int(t.Bytes(bits))-codeBytes)
	const chunk = 4 << 20
	w := Weight{DType: t.DType, Bits: bits, Q4Group64: t.Q4Group64, Rows: 1}
	for start := 0; start < count; start += chunk {
		if err := ctx.Err(); err != nil {
			return err
		}
		w.Cols = min(chunk, count-start)
		groups := w.Cols / w.groupSize()
		codes := w.Cols * bits / 8
		n := codes + 4*groups
		if bits == 8 {
			n += 4 * groups
		}
		if cap(w.Data) < n {
			w.Data = make([]byte, n)
		}
		w.Data = w.Data[:n]
		src := io.NewSectionReader(f, t.Offset+int64(start*size), int64(w.Cols*size))
		if err := w.convert(src, groups); err != nil {
			return err
		}
		if _, err := dst.Write(w.Data[:codes]); err != nil {
			return err
		}
		offset := 4 * (start / w.groupSize())
		copy(meta[offset:], w.Data[codes:codes+4*groups])
		if bits == 8 {
			copy(meta[len(meta)/2+offset:], w.Data[codes+4*groups:])
		}
	}
	_, err = dst.Write(meta)
	return err
}

func (x *Export) ID() string { return x.manifest.ID }

func (x *Export) Tensors() int { return len(x.manifest.Tensors) }
