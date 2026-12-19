package main

import (
	"math"
	"testing"
)

func near(t *testing.T, a, b float64) {
	t.Helper()
	if math.Abs(a-b) > 1e-7 || math.IsNaN(a) {
		t.Fatal(a, b)
	}
}
func TestCholesky(t *testing.T) {
	h := Triangle{{4}, {2, 3}}
	if err := factor(h); err != nil {
		t.Fatal(err)
	}
	x := solve(h, []float64{6, 5})
	near(t, x[0], 1)
	near(t, x[1], 1)
	near(t, uncertainty(h, []float64{1, 0}), math.Sqrt(3./8))
	if factor(Triangle{{1}, {3, 1}}) == nil {
		t.Fatal("indefinite matrix accepted")
	}
}
func TestFiniteDifference(t *testing.T) {
	rows := []Example{{[]float64{1, 2}, 1, "a"}, {[]float64{2, -1}, .5, "b"}}
	w := []float64{.1, .6}
	g, h := derivatives(rows, w, 2)
	const e = 1e-5
	for i := range w {
		w[i] += e
		a := objective(rows, w, 2)
		ga, _ := derivatives(rows, w, 2)
		w[i] -= 2 * e
		b := objective(rows, w, 2)
		gb, _ := derivatives(rows, w, 2)
		w[i] += e
		near(t, g[i], (a-b)/(2*e))
		for j := 0; j <= i; j++ {
			near(t, h[i][j], (ga[j]-gb[j])/(2*e))
		}
	}
}
func TestReversalAndNullFeature(t *testing.T) {
	y, z := 1., 0.
	a, b := []float64{2, 3}, []float64{1, 3}
	d := Input{[]string{"signal", "unused"}, []Comparison{{"a", a, b, &y}, {"b", b, a, &z}}, 2}
	r, err := analyze(d, 40)
	if err != nil {
		t.Fatal(err)
	}
	near(t, r.Coefficients[1].SD, 1/math.Sqrt(2))
	near(t, r.Coefficients[1].Mean, 0)
	near(t, r.Predictions[0].Probability+r.Predictions[1].Probability, 1)
	for i := 1; i < len(r.Objective); i++ {
		if r.Objective[i] > r.Objective[i-1] {
			t.Fatal(r.Objective)
		}
	}
}
func TestQuadrature(t *testing.T) {
	for _, mu := range []float64{-100, -1, 0, 1, 100} {
		near(t, marginal(mu, 0), logistic(mu))
		near(t, marginal(mu, 2)+marginal(-mu, 2), 1)
	}
}
func TestMissingLabel(t *testing.T) {
	if _, err := analyze(Input{[]string{"q"}, []Comparison{{"a", []float64{1}, []float64{2}, nil}}, 1}, 40); err == nil {
		t.Fatal("no label")
	}
}
