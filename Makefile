PLATFORMS := linux-amd64 linux-arm64 darwin-amd64 darwin-arm64 windows-amd64 windows-arm64
LDFLAGS := -s -w

.PHONY: build test test-wasm demo demo-e2e dist $(PLATFORMS)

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

# The browser demo, as static files in bin/site. Run demo/models/fetch.sh first.
SITE := bin/site
TEXT_MODEL := demo/models/fetched/ch_PP-OCRv3_rec_infer.onnx

demo:
	@test -f $(TEXT_MODEL) || { echo "run demo/models/fetch.sh first" >&2; exit 1; }
	mkdir -p $(SITE)/models
	cp -R demo/web/. $(SITE)/
	cp "$$(go env GOROOT)/lib/wasm/wasm_exec.js" $(SITE)/
	$(WASM_ENV) go build -trimpath -ldflags "$(LDFLAGS)" -o bin/goonnx-simd.wasm ./demo/wasm
	GOOS=js GOARCH=wasm go build -trimpath -ldflags "$(LDFLAGS)" -o bin/goonnx.wasm ./demo/wasm
	gzip -9 -n -c bin/goonnx-simd.wasm > $(SITE)/goonnx-simd.bin
	gzip -9 -n -c bin/goonnx.wasm > $(SITE)/goonnx.bin
	cp demo/models/mnist.onnx demo/models/LICENSES.md $(SITE)/models/
	gzip -9 -n -c $(TEXT_MODEL) > $(SITE)/models/text.bin
	@ls -l $(SITE)/*.bin $(SITE)/models/text.bin

# Browser tests for the built demo (Playwright, Chromium).
demo-e2e: demo
	cd demo/e2e && npm ci --no-audit --no-fund && npx playwright test --trace off

# Static binaries for every platform (no cgo anywhere).
dist: $(PLATFORMS)

$(PLATFORMS):
	CGO_ENABLED=0 GOOS=$(word 1,$(subst -, ,$@)) GOARCH=$(word 2,$(subst -, ,$@)) \
		go build -trimpath -ldflags "$(LDFLAGS)" -o dist/goonnx-$@$(if $(findstring windows,$@),.exe,) ./cmd/goonnx
