//go:build !geluexperiment

package goonnx

// Keep the default graph intact until the MiniLM latency gate passes.
func (m *Model) fuseErfGelu() {}
