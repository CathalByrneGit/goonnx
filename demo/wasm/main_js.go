//go:build js

// Command wasm is the browser demo's WebAssembly program. It runs in a Web
// Worker (demo/web/worker.js) and passes requests to demo/session.
//
// The worker calls goonnxRequest(id, op, args) and receives every answer
// through the goonnxReply(message) function it defines.
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"syscall/js"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/goonnx/demo/session"
)

var (
	s  = session.New()
	mu sync.Mutex // one request at a time
	// cancel is set by goonnxCancel, which the worker calls outside the
	// request queue when the visitor presses Stop.
	cancel atomic.Bool
)

func main() {
	js.Global().Set("goonnxRequest", js.FuncOf(func(this js.Value, a []js.Value) any {
		if len(a) < 3 {
			return nil
		}
		id, op, args := a[0].Int(), a[1].String(), a[2]
		// A js.FuncOf callback must return at once; the work runs in a goroutine.
		go handle(id, op, args)
		return nil
	}))
	js.Global().Set("goonnxCancel", js.FuncOf(func(js.Value, []js.Value) any {
		cancel.Store(true)
		return nil
	}))
	reply(map[string]any{"type": "ready", "version": onnx.Version, "kernel": onnx.SIMD()})
	select {}
}

func reply(msg map[string]any) {
	js.Global().Call("goonnxReply", js.ValueOf(msg))
}

func handle(id int, op string, args js.Value) {
	mu.Lock()
	defer mu.Unlock()
	value, err := run(id, op, args)
	if err != nil {
		reply(map[string]any{"type": "error", "id": id, "message": err.Error()})
		return
	}
	reply(map[string]any{"type": "result", "id": id, "value": value})
}

// run performs one request. Results are plain JS values: JSON text parsed
// by the worker, or a Uint8Array for bytes.
func run(id int, op string, args js.Value) (any, error) {
	switch op {
	case "loadChat":
		return nil, s.LoadChat(bytesOf(args.Get("model")), bytesOf(args.Get("tokenizer")))
	case "chat":
		cancel.Store(false)
		st, err := s.Chat(args.Get("prompt").String(),
			func(piece string) { reply(map[string]any{"type": "piece", "id": id, "piece": piece}) },
			func() bool {
				// Sleeping hands control back to the worker's event loop, so a
				// Stop message can be delivered between tokens.
				time.Sleep(time.Millisecond)
				return cancel.Load()
			})
		if err != nil {
			return nil, err
		}
		return asJSON(st)
	case "loadTranscribe":
		return nil, s.LoadTranscribe(bytesOf(args.Get("encoder")), bytesOf(args.Get("encoderData")),
			bytesOf(args.Get("decoder")), bytesOf(args.Get("decoderData")), bytesOf(args.Get("tokenizer")))
	case "transcribe":
		cancel.Store(false)
		st, err := s.Transcribe(floatsOf(args.Get("pcm")), args.Get("language").String(), args.Get("mode").String(),
			func(piece string) { reply(map[string]any{"type": "piece", "id": id, "piece": piece}) },
			func() bool {
				time.Sleep(time.Millisecond)
				return cancel.Load()
			})
		if err != nil {
			return nil, err
		}
		return asJSON(st)
	case "loadDigit":
		return nil, s.LoadDigit(bytesOf(args.Get("model")))
	case "digit":
		r, err := s.Digit(bytesOf(args.Get("gray")), args.Get("w").Int(), args.Get("h").Int())
		if err != nil || r == nil {
			return nil, err
		}
		return asJSON(r)
	case "loadText":
		return nil, s.LoadText(bytesOf(args.Get("model")))
	case "text":
		r, err := s.Text(bytesOf(args.Get("rgba")), args.Get("w").Int(), args.Get("h").Int())
		if err != nil {
			return nil, err
		}
		return asJSON(r)
	case "loadModel":
		r, err := s.LoadModel(bytesOf(args.Get("model")))
		if err != nil {
			return nil, err
		}
		return asJSON(r)
	case "runModel":
		in := map[string]session.InputSpec{}
		inputs := args.Get("inputs")
		if inputs.Truthy() {
			keys := js.Global().Get("Object").Call("keys", inputs)
			for i := 0; i < keys.Length(); i++ {
				name := keys.Index(i).String()
				in[name] = specOf(inputs.Get(name))
			}
		}
		r, err := s.RunModel(in)
		if err != nil {
			return nil, err
		}
		return asJSON(r)
	case "output":
		b, err := s.Output(args.Get("name").String())
		if err != nil {
			return nil, err
		}
		u := js.Global().Get("Uint8Array").New(len(b))
		js.CopyBytesToJS(u, b)
		return u, nil
	}
	return nil, fmt.Errorf("unknown request %q", op)
}

// asJSON marshals v and parses it in JavaScript, so the worker receives a
// plain object.
func asJSON(v any) (any, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return js.Global().Get("JSON").Call("parse", string(b)), nil
}

// bytesOf copies an ArrayBuffer or typed array into Go.
func bytesOf(v js.Value) []byte {
	if !v.Truthy() {
		return nil
	}
	u8 := js.Global().Get("Uint8Array")
	if !v.InstanceOf(u8) {
		if buf := v.Get("buffer"); buf.Truthy() { // another typed array
			v = u8.New(buf, v.Get("byteOffset"), v.Get("byteLength"))
		} else {
			v = u8.New(v)
		}
	}
	b := make([]byte, v.Length())
	js.CopyBytesToGo(b, v)
	return b
}

func specOf(v js.Value) session.InputSpec {
	str := func(k string) string {
		if x := v.Get(k); x.Type() == js.TypeString {
			return x.String()
		}
		return ""
	}
	num := func(k string) int {
		if x := v.Get(k); x.Type() == js.TypeNumber {
			return x.Int()
		}
		return 0
	}
	spec := session.InputSpec{Kind: str("kind"), Norm: str("norm"), W: num("w"), H: num("h"), BGR: v.Get("bgr").Truthy()}
	if sh := v.Get("shape"); sh.Truthy() {
		for i := 0; i < sh.Length(); i++ {
			d := sh.Index(i)
			if d.Type() != js.TypeNumber {
				spec.Shape = append(spec.Shape, 0) // refused by the session
				continue
			}
			f := d.Float()
			if f != float64(int(f)) || f > 1<<53 || f < -(1<<53) {
				spec.Shape = append(spec.Shape, 0)
				continue
			}
			spec.Shape = append(spec.Shape, int(f))
		}
	}
	spec.Data = bytesOf(v.Get("data"))
	return spec
}

// floatsOf reads little-endian float32 samples sent as a Uint8Array.
func floatsOf(v js.Value) []float32 {
	b := bytesOf(v)
	f := make([]float32, len(b)/4)
	for i := range f {
		f[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return f
}
