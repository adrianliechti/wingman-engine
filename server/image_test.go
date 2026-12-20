package main

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/adrianliechti/wingman-engine/server/local"
)

func TestImageAPI(t *testing.T) {
	h := imageHandler("turbo", local.NewRenderer(t.TempDir(), "cpu", 0))
	for _, tc := range []struct {
		body    string
		code    int
		message string
	}{
		{`{"model":"turbo","prompt":"kite","output_format":"webp"}`, 400, "PNG"},
		{`{"model":"turbo","prompt":""}`, 400, "prompt"},
		{`{"model":"missing","prompt":"kite"}`, 404, "missing"},
	} {
		req := httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(tc.body))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != tc.code || !strings.Contains(w.Body.String(), tc.message) {
			t.Fatal(w.Code, w.Body.String())
		}
	}
}
