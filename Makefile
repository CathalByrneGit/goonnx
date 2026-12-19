PLATFORMS := linux-amd64 linux-arm64 darwin-amd64 darwin-arm64 windows-amd64 windows-arm64
LDFLAGS := -s -w

.PHONY: build test dist $(PLATFORMS)

build:
	CGO_ENABLED=0 go build -trimpath -ldflags "$(LDFLAGS)" -o bin/goonnx ./cmd/goonnx

test:
	go test ./...

# Static binaries for every platform (no cgo anywhere).
dist: $(PLATFORMS)

$(PLATFORMS):
	CGO_ENABLED=0 GOOS=$(word 1,$(subst -, ,$@)) GOARCH=$(word 2,$(subst -, ,$@)) \
		go build -trimpath -ldflags "$(LDFLAGS)" -o dist/goonnx-$@$(if $(findstring windows,$@),.exe,) ./cmd/goonnx
