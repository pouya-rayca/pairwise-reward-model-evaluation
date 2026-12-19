// Command engines fits a regularized logistic reward function by damped Newton steps.
// A Laplace approximation provides predictive uncertainty on pair comparisons.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
)

type Comparison struct {
	Prompt      string
	Left, Right []float64
	Label       *float64
}
type Input struct {
	Features    []string
	Comparisons []Comparison
	Penalty     float64
}
type Example struct {
	X      []float64
	Y      float64
	Prompt string
}
type Coefficient struct {
	Name string  `json:"feature"`
	Mean float64 `json:"map"`
	SD   float64 `json:"local_sd"`
}
type Prediction struct {
	Prompt      string     `json:"prompt"`
	Logit       float64    `json:"logit"`
	SD          float64    `json:"logit_sd"`
	Probability float64    `json:"posterior_mean_probability"`
	Interval    [2]float64 `json:"probability_interval"`
}
type Report struct {
	Objective           []float64     `json:"objective_trace"`
	Coefficients        []Coefficient `json:"coefficients"`
	Predictions         []Prediction  `json:"comparisons"`
	EffectiveParameters float64       `json:"effective_dimension"`
}

func design(in Input) ([]Example, []float64, error) {
	p := len(in.Features)
	if p == 0 || p > 256 || len(in.Comparisons) == 0 || !(in.Penalty > 0) {
		return nil, nil, errors.New("need 1 to 256 features, positive penalty and comparisons")
	}
	seen := map[string]bool{}
	for _, name := range in.Features {
		if seen[name] || name == "" {
			return nil, nil, errors.New("duplicate or empty feature")
		}
		seen[name] = true
	}
	var rows []Example
	scale := make([]float64, p)
	for i, c := range in.Comparisons {
		if c.Prompt == "" || len(c.Left) != p || len(c.Right) != p || c.Label == nil || (*c.Label != 0 && *c.Label != .5 && *c.Label != 1) {
			return nil, nil, fmt.Errorf("invalid comparison %d", i)
		}
		v := make([]float64, p)
		for j := range v {
			v[j] = c.Left[j] - c.Right[j]
			scale[j] = math.Hypot(scale[j], v[j])
		}
		rows = append(rows, Example{v, *c.Label, c.Prompt})
	}
	for j := range scale {
		if math.IsInf(scale[j], 0) || math.IsNaN(scale[j]) {
			return nil, nil, errors.New("feature range exceeds floating-point limits")
		}
		scale[j] /= math.Sqrt(float64(len(rows)))
		if scale[j] == 0 {
			scale[j] = 1
		}
		for _, row := range rows {
			row.X[j] /= scale[j]
		}
	}
	return rows, scale, nil
}
func dot(a, b []float64) float64 {
	var sum float64
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}
func logistic(z float64) float64 {
	if z < 0 {
		v := math.Exp(z)
		return v / (1 + v)
	}
	return 1 / (1 + math.Exp(-z))
}
func objective(rows []Example, w []float64, penalty float64) float64 {
	loss := penalty * dot(w, w) / 2
	for _, row := range rows {
		z := dot(w, row.X)
		loss += math.Max(z, 0) - row.Y*z + math.Log1p(math.Exp(-math.Abs(z)))
	}
	return loss
}

type Triangle [][]float64

func derivatives(rows []Example, w []float64, penalty float64) ([]float64, Triangle) {
	g := make([]float64, len(w))
	h := make(Triangle, len(w))
	for i, x := range w {
		g[i] = x * penalty
		h[i] = make([]float64, i+1)
		h[i][i] = penalty
	}
	for _, r := range rows {
		z := dot(w, r.X)
		p := logistic(z)
		variance := p * logistic(-z)
		for i, x := range r.X {
			g[i] += (p - r.Y) * x
			for j := 0; j <= i; j++ {
				h[i][j] += x * r.X[j] * variance
			}
		}
	}
	return g, h
}

// factor overwrites the lower triangle of H with L where H = L Lᵀ.
func factor(h Triangle) error {
	for i := range h {
		for j := 0; j <= i; j++ {
			value := h[i][j] - dot(h[i][:j], h[j][:j])
			if i == j {
				if !(value > 0) {
					return errors.New("singular curvature; increase regularization")
				}
				h[i][j] = math.Sqrt(value)
			} else {
				h[i][j] = value / h[j][j]
			}
		}
	}
	return nil
}
func forward(l Triangle, b []float64) []float64 {
	x := slices.Clone(b)
	for i := range x {
		x[i] = (x[i] - dot(l[i][:i], x[:i])) / l[i][i]
	}
	return x
}
func solve(l Triangle, g []float64) []float64 {
	x := forward(l, g)
	for i := len(x) - 1; i >= 0; i-- {
		for j := i + 1; j < len(x); j++ {
			x[i] -= x[j] * l[j][i]
		}
		x[i] /= l[i][i]
	}
	return x
}
func uncertainty(l Triangle, v []float64) float64 {
	x := forward(l, v)
	return math.Sqrt(dot(x, x))
}
func fit(rows []Example, p int, penalty float64, iterations int) ([]float64, Triangle, []float64, error) {
	w := make([]float64, p)
	current := objective(rows, w, penalty)
	trace := []float64{current}
	for i := 0; i <= iterations; i++ {
		g, h := derivatives(rows, w, penalty)
		if err := factor(h); err != nil {
			return nil, nil, trace, err
		}
		direction := solve(h, g)
		slope := dot(g, direction)
		if slope < 1e-14 {
			return w, h, trace, nil
		}
		if i == iterations {
			break
		}
		accepted := false
		for step := 1.; step >= 1e-12; step /= 2 {
			candidate := make([]float64, p)
			for j := range w {
				candidate[j] = w[j] - step*direction[j]
			}
			value := objective(rows, candidate, penalty)
			if value <= current-1e-4*step*slope {
				current = value
				w = candidate
				trace = append(trace, value)
				accepted = true
				break
			}
		}
		if !accepted {
			return nil, nil, trace, errors.New("line search stalled")
		}
	}
	return nil, nil, trace, errors.New("Newton iteration limit reached")
}

// Integrate the logistic transform against a standard normal via symmetric
// midpoint quadrature. Normalizing the weights preserves reversal symmetry.
func marginal(mu, sd float64) float64 {
	var total, mass float64
	for i := 0; i < 512; i++ {
		x := (float64(i)+.5)/32 - 8
		pdf := math.Exp(-.5 * x * x)
		total += logistic(mu+sd*x) * pdf
		mass += pdf
	}
	return total / mass
}
func analyze(data Input, iterations int) (Report, error) {
	if iterations < 1 || iterations > 1000 {
		return Report{}, errors.New("iterations must be between 1 and 1000")
	}
	rows, scale, err := design(data)
	if err != nil {
		return Report{}, err
	}
	w, l, trace, err := fit(rows, len(scale), data.Penalty, iterations)
	if err != nil {
		return Report{}, err
	}
	r := Report{Objective: trace}
	for i, name := range data.Features {
		basis := make([]float64, len(w))
		basis[i] = 1
		sd := uncertainty(l, basis)
		r.EffectiveParameters += 1 - data.Penalty*sd*sd
		r.Coefficients = append(r.Coefficients, Coefficient{name, w[i] / scale[i], sd / scale[i]})
	}
	for _, row := range rows {
		mean := dot(w, row.X)
		sd := uncertainty(l, row.X)
		interval := [2]float64{logistic(mean - 1.959964*sd), logistic(mean + 1.959964*sd)}
		r.Predictions = append(r.Predictions, Prediction{row.Prompt, mean, sd, marginal(mean, sd), interval})
	}
	return r, nil
}
func run() error {
	iterations := flag.Int("iterations", 100, "maximum damped Newton steps")
	flag.Parse()
	data := Input{Penalty: 1}
	if err := json.NewDecoder(os.Stdin).Decode(&data); err != nil {
		return err
	}
	report, err := analyze(data, *iterations)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
