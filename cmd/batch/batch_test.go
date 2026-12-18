package main

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestInvalidManifest(t *testing.T) {
	for _, s := range []string{"", "{}", `{"id":"bad/route","data":{}}`, `{"id":"x","data":[]}`, "{\"id\":\"a\",\"data\":{}}\n{\"id\":\"a\",\"data\":{}}"} {
		if _, err := readManifest(strings.NewReader(s)); err == nil {
			t.Fatal(s)
		}
	}
}
func TestOutcomes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "PUT" {
			t.Error("wrong method")
		}
		if r.URL.Path == "/runs/b" {
			w.WriteHeader(409)
			return
		}
		fmt.Fprint(w, `{"id":"a","sequence":1}`)
	}))
	defer server.Close()
	tasks, err := readManifest(strings.NewReader(`{"id":"a","data":{}}
{"id":"b","data":{}}
{"id":"c","data":{}}`))
	if err != nil {
		t.Fatal(err)
	}
	results := process(context.Background(), server.URL, tasks, 2)
	if results[0].Sequence != 1 || results[1].Status != 409 || results[2].Failure == "" {
		t.Fatal(results)
	}
}
