PLATFORMS := linux-amd64 linux-arm64 darwin-amd64 darwin-arm64 windows-amd64 windows-arm64
LDFLAGS := -s -w

.PHONY: build test test-wasm dist $(PLATFORMS)

build:
	CGO_ENABLED=0 go build -trimpath -ldflags "$(LDFLAGS)" -o bin/goonnx ./cmd/goonnx

test:
	go test ./...

WASM_ENV := GOOS=js GOARCH=wasm GOEXPERIMENT=simd
# The environment is cleared because Go's wasm runner fails on a large one.
WASM_RUN = env -i PATH="$$PATH" HOME="$$HOME" "$$(go env GOROOT)/lib/wasm/go_js_wasm_exec"

test-wasm:
	mkdir -p bin
	$(WASM_ENV) go test -c -o bin/simd.test.wasm .
	GOOS=js GOARCH=wasm go test -c -o bin/generic.test.wasm .
	$(WASM_RUN) bin/simd.test.wasm -test.v
	$(WASM_RUN) bin/generic.test.wasm -test.v
	$(WASM_ENV) go test -c -o bin/session.test.wasm ./demo/session
	cd demo/session && $(WASM_RUN) ../../bin/session.test.wasm -test.v

# Static binaries for every platform (no cgo anywhere).
dist: $(PLATFORMS)

$(PLATFORMS):
	CGO_ENABLED=0 GOOS=$(word 1,$(subst -, ,$@)) GOARCH=$(word 2,$(subst -, ,$@)) \
		go build -trimpath -ldflags "$(LDFLAGS)" -o dist/goonnx-$@$(if $(findstring windows,$@),.exe,) ./cmd/goonnx
