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
	r := bufio.NewReader(f)
	magic := make([]byte, 8)
	if _, err := io.ReadFull(r, magic); err != nil {
		return nil, err
	}
	if !bytes.HasPrefix(magic, []byte("\x93NUMPY")) {
		return nil, fmt.Errorf("npy: bad magic")
	}
	var hlen int
	if magic[6] == 1 {
		var l uint16
		binary.Read(r, binary.LittleEndian, &l)
		hlen = int(l)
	} else {
		var l uint32
		binary.Read(r, binary.LittleEndian, &l)
		hlen = int(l)
	}
	hdr := make([]byte, hlen)
	if _, err := io.ReadFull(r, hdr); err != nil {
		return nil, err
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
	for _, s := range strings.Split(shp[1], ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		v, err := strconv.Atoi(s)
		if err != nil {
			return nil, err
		}
		shape = append(shape, v)
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	n := numel(shape)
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
	case "|i1", "|u1", "|b1":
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
	return nil, fmt.Errorf("npy: unsupported dtype %s", descr[1])
}

// WriteNpy saves a tensor as .npy (float32 or int64).
func WriteNpy(path string, t *Tensor) error {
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
	return os.WriteFile(path, buf.Bytes(), 0o644)
}
