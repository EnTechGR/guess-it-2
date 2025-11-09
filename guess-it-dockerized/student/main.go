package main

import (
	"fmt"
	"math"
	"os"
	"sort"
)

type Stats struct {
	count  int
	sumY   float64
	sumXY  float64
	values []int
}

var stats Stats

func main() {
	stats.values = make([]int, 0, 15000)

	var num int
	for {
		_, err := fmt.Fscan(os.Stdin, &num)
		if err != nil {
			break
		}

		stats.values = append(stats.values, num)
		stats.sumY += float64(num)
		stats.sumXY += float64(stats.count) * float64(num)
		stats.count++

		low, up := predictRange()
		fmt.Println(low, up)
	}
}

func predictRange() (int, int) {
	n := stats.count

	// Very early stage
	if n < 3 {
		return 1, 30
	}

	if n < 6 {
		return quickMedianRange(25)
	}

	// Calculate trend strength
	trendStrength := calculateTrendStrength()
	
	// For very strong trends, use ultra-tight regression
	if trendStrength > 0.90 && n >= 8 {
		return ultraTightRegression()
	}

	if trendStrength > 0.82 && n >= 10 {
		return tightRegression()
	}

	// Default: aggressive median approach
	return aggressiveMedianRange()
}

// Ultra-tight regression for very strong linear trends
func ultraTightRegression() (int, int) {
	n := stats.count
	nf := float64(n)
	
	sumX := nf * (nf - 1) / 2
	sumX2 := nf * (nf - 1) * (2*nf - 1) / 6
	
	m := (nf*stats.sumXY - sumX*stats.sumY) / (nf*sumX2 - sumX*sumX)
	meanY := stats.sumY / nf
	b := meanY - m*(sumX/nf)
	
	predicted := m*nf + b
	
	// Use only last 20 residuals for margin calculation
	recentStart := max(0, n-20)
	absResid := make([]float64, 0, n-recentStart)
	
	for i := recentStart; i < n; i++ {
		predictedI := m*float64(i) + b
		residual := math.Abs(float64(stats.values[i]) - predictedI)
		absResid = append(absResid, residual)
	}
	
	sort.Float64s(absResid)
	
	// Use 60th percentile (aggressive)
	idx := int(0.60 * float64(len(absResid)))
	if idx >= len(absResid) {
		idx = len(absResid) - 1
	}
	q60 := absResid[idx]
	
	// Ultra-tight margin
	margin := q60 * 0.95
	margin = math.Max(margin, 6.0)  // Minimum 6
	margin = math.Min(margin, 20.0) // Maximum 20
	
	low := int(math.Max(1, math.Round(predicted-margin)))
	up := int(math.Round(predicted + margin))
	
	return low, up
}

// Tight regression for strong trends
func tightRegression() (int, int) {
	n := stats.count
	nf := float64(n)
	
	sumX := nf * (nf - 1) / 2
	sumX2 := nf * (nf - 1) * (2*nf - 1) / 6
	
	m := (nf*stats.sumXY - sumX*stats.sumY) / (nf*sumX2 - sumX*sumX)
	meanY := stats.sumY / nf
	b := meanY - m*(sumX/nf)
	
	predicted := m*nf + b
	
	// Use last 25 residuals
	recentStart := max(0, n-25)
	absResid := make([]float64, 0, n-recentStart)
	
	for i := recentStart; i < n; i++ {
		predictedI := m*float64(i) + b
		residual := math.Abs(float64(stats.values[i]) - predictedI)
		absResid = append(absResid, residual)
	}
	
	sort.Float64s(absResid)
	
	// Use 65th percentile
	idx := int(0.65 * float64(len(absResid)))
	if idx >= len(absResid) {
		idx = len(absResid) - 1
	}
	q65 := absResid[idx]
	
	margin := q65 * 1.05
	margin = math.Max(margin, 8.0)
	margin = math.Min(margin, 25.0)
	
	low := int(math.Max(1, math.Round(predicted-margin)))
	up := int(math.Round(predicted + margin))
	
	return low, up
}

// Aggressive median-based approach (tighter than your ±45)
func aggressiveMedianRange() (int, int) {
	n := stats.count
	
	// Use last 30 values
	windowSize := min(30, n)
	start := n - windowSize
	recent := stats.values[start:]
	
	// Filter outliers
	filtered := filterOutliers(recent, 1.8)
	if len(filtered) < 3 {
		filtered = recent
	}
	
	median := calculateMedian(filtered)
	mad := calculateMAD(filtered, median)
	
	// Calculate volatility
	vol := calculateVolatility(recent)
	
	// Base margin: much tighter than 45
	margin := 28.0
	
	// Adjust based on MAD
	if mad > 0 {
		madMargin := float64(mad) * 2.0
		margin = math.Max(margin, madMargin)
	}
	
	// Adjust based on volatility
	if vol < 0.08 {
		margin = 20.0
	} else if vol < 0.15 {
		margin = 25.0
	} else if vol > 0.30 {
		margin = 35.0
	} else if vol > 0.45 {
		margin = 42.0
	}
	
	// Cap maximum
	margin = math.Min(margin, 45.0)
	
	low := max(1, median-int(math.Round(margin)))
	up := median + int(math.Round(margin))
	
	return low, up
}

// Quick median range for early predictions
func quickMedianRange(margin int) (int, int) {
	if stats.count == 0 {
		return 1, 30
	}
	
	median := calculateMedian(stats.values)
	low := max(1, median-margin)
	up := median + margin
	
	return low, up
}

// Calculate R-squared
func calculateTrendStrength() float64 {
	n := stats.count
	if n < 3 {
		return 0
	}
	
	nf := float64(n)
	sumX := nf * (nf - 1) / 2
	sumX2 := nf * (nf - 1) * (2*nf - 1) / 6
	
	denominator := nf*sumX2 - sumX*sumX
	if denominator == 0 {
		return 0
	}
	
	m := (nf*stats.sumXY - sumX*stats.sumY) / denominator
	meanY := stats.sumY / nf
	meanX := sumX / nf
	b := meanY - m*meanX
	
	var ssRes, ssTot float64
	for i := 0; i < n; i++ {
		yi := float64(stats.values[i])
		predicted := m*float64(i) + b
		ssRes += (yi - predicted) * (yi - predicted)
		ssTot += (yi - meanY) * (yi - meanY)
	}
	
	if ssTot == 0 {
		return 0
	}
	
	return math.Max(0, 1-(ssRes/ssTot))
}

// Simple volatility
func calculateVolatility(values []int) float64 {
	if len(values) < 2 {
		return 0.5
	}
	
	var sum, sumSq float64
	for _, v := range values {
		val := float64(v)
		sum += val
		sumSq += val * val
	}
	
	mean := sum / float64(len(values))
	variance := (sumSq / float64(len(values))) - (mean * mean)
	if variance < 0 {
		variance = 0
	}
	stdDev := math.Sqrt(variance)
	
	if mean != 0 {
		return stdDev / mean
	}
	return 0.5
}

func calculateMedian(arr []int) int {
	if len(arr) == 0 {
		return 0
	}
	s := make([]int, len(arr))
	copy(s, arr)
	sort.Ints(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func calculateMAD(arr []int, median int) int {
	if len(arr) == 0 {
		return 0
	}
	devs := make([]int, 0, len(arr))
	for _, v := range arr {
		devs = append(devs, abs(v-median))
	}
	return calculateMedian(devs)
}

func filterOutliers(arr []int, iqrMultiplier float64) []int {
	if len(arr) <= 5 {
		return arr
	}
	
	sorted := make([]int, len(arr))
	copy(sorted, arr)
	sort.Ints(sorted)
	
	q1 := sorted[len(sorted)/4]
	q3 := sorted[3*len(sorted)/4]
	iqr := q3 - q1
	
	lowerBound := q1 - int(iqrMultiplier*float64(iqr))
	upperBound := q3 + int(iqrMultiplier*float64(iqr))
	
	var filtered []int
	for _, num := range arr {
		if num >= lowerBound && num <= upperBound {
			filtered = append(filtered, num)
		}
	}
	
	return filtered
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}