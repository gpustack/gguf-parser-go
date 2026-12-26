package gguf_parser

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestUseOllamaTokenHosts(t *testing.T) {
	registryURL, tokenHost, tokenRequests := otherHostRegistry(t, false)

	model := ParseOllamaModel("model", SetOllamaModelBaseURL(registryURL))
	_, err := ParseGGUFFileFromOllamaModel(context.Background(), model, SkipCache(), UseOllamaTokenHosts(tokenHost))

	// The registry has no model, so an authorized request gets 404.
	assert.ErrorContains(t, err, "status code 404")
	assert.Equal(t, 1, *tokenRequests)
}
