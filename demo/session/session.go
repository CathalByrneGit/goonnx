// Package session holds the browser demo's logic: reading a drawn digit,
// reading a line of text, and inspecting and running a visitor's own model.
// It is plain Go on goonnx's public API, so it is tested natively; the
// WebAssembly program in demo/wasm only passes messages to it.
package session

import (
	"errors"
	"fmt"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Session holds the loaded models. It is not safe for concurrent use: the
// worker sends one request at a time.
type Session struct {
	digit *onnx.Model
	text  *textModel
	own   *onnx.Model
	chat  *chatModel
	// speech is the speech-to-text model, once loaded.
	speech *speechModel
	// ownInfo describes the visitor's model, supported or not.
	ownInfo *onnx.ModelInfo
	// outputs are the last run's results, kept for download.
	outputs map[string]*onnx.Tensor
}

// damaged is what a visitor sees when goonnx panics on their model.
var damaged = errors.New("goonnx could not run this model. The file may be damaged.")

// New makes a session. It runs every operator on the calling goroutine, so
// a panic inside goonnx can be recovered, and keeps the buffer pool small.
func New() *Session {
	onnx.SetThreads(1)
	onnx.SetBufferPoolLimit(128 << 20)
	return &Session{}
}

// guard turns a panic into the damaged-model error. Use it as
// defer guard(&err) in every exported method.
func guard(err *error) {
	if r := recover(); r != nil {
		*err = damaged
	}
}

// load prepares a model with a plain message on failure.
func load(b []byte) (m *onnx.Model, err error) {
	defer guard(&err)
	if len(b) == 0 {
		return nil, errors.New("The file is empty.")
	}
	m, err = onnx.Load(b)
	if err != nil {
		return nil, fmt.Errorf("goonnx could not load this model: %v.", err)
	}
	return m, nil
}
