// Batch submits a manifest to the local experiment service with bounded concurrency.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"regexp"
	"sync"
	"time"
)

type Request struct {
	ID     string          `json:"id"`
	Series string          `json:"series"`
	Data   json.RawMessage `json:"data"`
}
type Result struct {
	ID       string `json:"id"`
	Status   int    `json:"status"`
	Sequence int    `json:"sequence,omitempty"`
	Failure  string `json:"error,omitempty"`
}

func readManifest(reader io.Reader) ([]Request, error) {
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	valid := regexp.MustCompile("^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
	seen := make(map[string]bool)
	var tasks []Request
	for scanner.Scan() {
		var request Request
		if err := json.Unmarshal(scanner.Bytes(), &request); err != nil {
			return nil, fmt.Errorf("line %d: %w", len(tasks)+1, err)
		}
		if !valid.MatchString(request.ID) || seen[request.ID] || len(request.Data) == 0 || request.Data[0] != '{' {
			return nil, fmt.Errorf("invalid or duplicate request at line %d", len(tasks)+1)
		}
		if request.Series == "" {
			request.Series = "default"
		}
		seen[request.ID] = true
		tasks = append(tasks, request)
		if len(tasks) > 1000 {
			return nil, fmt.Errorf("manifest exceeds 1000 entries")
		}
	}
	if scanner.Err() != nil {
		return nil, scanner.Err()
	}
	if len(tasks) == 0 {
		return nil, fmt.Errorf("empty manifest")
	}
	return tasks, nil
}

func send(ctx context.Context, client *http.Client, base string, task Request) Result {
	result := Result{ID: task.ID}
	b, err := json.Marshal(map[string]any{"series": task.Series, "data": task.Data})
	if err != nil {
		result.Failure = err.Error()
		return result
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, base+"/runs/"+url.PathEscape(task.ID), bytes.NewReader(b))
	if err != nil {
		result.Failure = err.Error()
		return result
	}
	req.Header.Set("Content-Type", "application/json")
	response, err := client.Do(req)
	if err != nil {
		result.Failure = err.Error()
		return result
	}
	defer response.Body.Close()
	result.Status = response.StatusCode
	if result.Status != 200 && result.Status != 201 {
		result.Failure = response.Status
		return result
	}
	var ack struct {
		ID       string `json:"id"`
		Sequence int    `json:"sequence"`
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 8<<20)).Decode(&ack); err != nil || ack.ID != task.ID || ack.Sequence < 1 {
		result.Failure = "response did not identify committed experiment"
	} else {
		result.Sequence = ack.Sequence
	}
	return result
}

func process(ctx context.Context, base string, tasks []Request, workers int) []Result {
	client := &http.Client{Timeout: 90 * time.Second}
	defer client.CloseIdleConnections()
	results := make([]Result, len(tasks))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for index := range jobs {
				results[index] = send(ctx, client, base, tasks[index])
			}
		}()
	}
	for i := range tasks {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return results
}

func run() int {
	base := flag.String("base", "http://127.0.0.1:8000", "experiment service URL")
	workers := flag.Int("workers", 2, "maximum in-flight requests")
	flag.Parse()
	if *workers < 1 || *workers > 16 {
		fmt.Fprintln(os.Stderr, "workers must be between 1 and 16")
		return 2
	}
	tasks, err := readManifest(os.Stdin)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	code := 0
	for _, result := range process(ctx, *base, tasks, *workers) {
		if result.Failure != "" {
			code = 1
		}
		if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
			return 1
		}
	}
	return code
}
func main() { os.Exit(run()) }
