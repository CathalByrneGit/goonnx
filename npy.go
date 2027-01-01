package goonnx

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// ReadNpy loads a little-endian .npy file (float32/float64/int64/int32/uint8/bool).
func ReadNpy(path string) (*Tensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return DecodeNpy(bufio.NewReader(f))
}

// npyMaxElems bounds the element count a .npy header may declare, so a
// damaged or hostile file cannot make the reader allocate without limit.
const npyMaxElems = 1 << 31

// DecodeNpy reads a little-endian .npy stream (float32/float64/int64/int32/uint8/bool).
func DecodeNpy(r io.Reader) (*Tensor, error) {
	magic := make([]byte, 8)
	if _, err := io.ReadFull(r, magic); err != nil {
		return nil, fmt.Errorf("npy: file too short")
	}
	if !bytes.HasPrefix(magic, []byte("\x93NUMPY")) {
		return nil, fmt.Errorf("npy: not a .npy file")
	}
	var hlen int
	if magic[6] == 1 {
		var l uint16
		if err := binary.Read(r, binary.LittleEndian, &l); err != nil {
			return nil, fmt.Errorf("npy: file too short")
		}
		hlen = int(l)
	} else {
		var l uint32
		if err := binary.Read(r, binary.LittleEndian, &l); err != nil {
			return nil, fmt.Errorf("npy: file too short")
		}
		if l > 1<<20 {
			return nil, fmt.Errorf("npy: header too long")
		}
		hlen = int(l)
	}
	hdr := make([]byte, hlen)
	if _, err := io.ReadFull(r, hdr); err != nil {
		return nil, fmt.Errorf("npy: header cut off")
	}
	h := string(hdr)
	descr := regexp.MustCompile(`'descr':\s*'([^']+)'`).FindStringSubmatch(h)
	shp := regexp.MustCompile(`'shape':\s*\(([^)]*)\)`).FindStringSubmatch(h)
	if descr == nil || shp == nil {
		return nil, fmt.Errorf("npy: cannot parse header %q", h)
	}
	if strings.Contains(h, "'fortran_order': True") {
		return nil, fmt.Errorf("npy: fortran order not supported")
	}
	var shape []int
	n := 1
	for _, s := range strings.Split(shp[1], ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		v, err := strconv.Atoi(s)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("npy: bad dimension %q", s)
		}
		if v > 0 && n > npyMaxElems/v {
			return nil, fmt.Errorf("npy: shape (%s) is too large", shp[1])
		}
		n *= v
		shape = append(shape, v)
	}
	size := map[string]int{"<f4": 4, "<f8": 8, "<i8": 8, "<i4": 4, "|i1": 1, "|u1": 1, "|b1": 1}[descr[1]]
	if size == 0 {
		return nil, fmt.Errorf("npy: unsupported dtype %s", descr[1])
	}
	// Read what is there, up to what the header claims: a damaged header
	// cannot make the reader allocate more than the file holds.
	data, err := io.ReadAll(io.LimitReader(r, int64(n)*int64(size)))
	if err != nil || len(data) != n*size {
		return nil, fmt.Errorf("npy: data cut off (expected %d bytes for shape %v)", n*size, shape)
	}
	switch descr[1] {
	case "<f4":
		t := NewFloat(shape...)
		for i := 0; i < n; i++ {
			t.F[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		}
		return t, nil
	case "<f8":
		t := NewFloat(shape...)
		for i := 0; i < n; i++ {
			t.F[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(data[i*8:])))
		}
		return t, nil
	case "<i8":
		t := NewInt(shape...)
		for i := 0; i < n; i++ {
			t.I[i] = int64(binary.LittleEndian.Uint64(data[i*8:]))
		}
		return t, nil
	case "<i4":
		t := NewInt(shape...)
		for i := 0; i < n; i++ {
			t.I[i] = int64(int32(binary.LittleEndian.Uint32(data[i*4:])))
		}
		return t, nil
	default: // |i1, |u1, |b1
		t := NewInt(shape...)
		for i := 0; i < n; i++ {
			t.I[i] = int64(data[i])
			if descr[1] == "|i1" {
				t.I[i] = int64(int8(data[i]))
			}
		}
		if descr[1] == "|b1" {
			t.DType = Bool
		}
		return t, nil
	}
}

// WriteNpy saves a tensor as .npy (float32, int64 or bool).
func WriteNpy(path string, t *Tensor) error {
	var buf bytes.Buffer
	if err := EncodeNpy(&buf, t); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}

// EncodeNpy writes a tensor in .npy format (float32, int64 or bool).
func EncodeNpy(w io.Writer, t *Tensor) error {
	descr := "<f4"
	if t.DType == Int64 {
		descr = "<i8"
	} else if t.DType == Bool {
		descr = "|b1"
	}
	dims := make([]string, len(t.Shape))
	for i, d := range t.Shape {
		dims[i] = strconv.Itoa(d)
	}
	shape := strings.Join(dims, ", ")
	if len(dims) == 1 {
		shape += ","
	}
	h := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, shape)
	pad := 16 - (10+len(h)+1)%16
	h += strings.Repeat(" ", pad%16) + "\n"
	var buf bytes.Buffer
	buf.WriteString("\x93NUMPY\x01\x00")
	binary.Write(&buf, binary.LittleEndian, uint16(len(h)))
	buf.WriteString(h)
	switch t.DType {
	case Float32:
		binary.Write(&buf, binary.LittleEndian, t.F)
	case Int64:
		binary.Write(&buf, binary.LittleEndian, t.I)
	case Bool:
		for _, v := range t.I {
			buf.WriteByte(byte(v))
		}
	}
	_, err := w.Write(buf.Bytes())
	return err
}
