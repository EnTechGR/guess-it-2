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

		// Update statistics
		y := float64(num)
		x := float64(stats.count)
		
		stats.sumY += y
		stats.sumXY += x * y
		stats.values = append(stats.values, num)
		stats.count++

		// Predict range for next value
		low, up := predictRange()
		fmt.Println(low, up)
	}
}

func predictRange() (int, int) {
	n := stats.count
	
	// Very early stage
	if n < 5 {
		return medianBasedRange(stats.values, 25, 1.5)
	}
	
	if n < 12 {
		return medianBasedRange(stats.values, 20, 1.4)
	}
	
	// Calculate linear trend strength
	trendStrength := calculateTrendStrength()
	
	// Very strong linear trend: aggressive tight bounds
	if trendStrength > 0.93 && n > 40 {
		return regressionBasedRange(8, 1.1)
	}
	
	// Strong linear trend
	if trendStrength > 0.88 && n > 30 {
		return regressionBasedRange(10, 1.2)
	}
	
	// Good trend
	if trendStrength > 0.80 && n > 25 {
		return regressionBasedRange(12, 1.3)
	}
	
	// Moderate trend
	if trendStrength > 0.70 && n > 20 {
		return regressionBasedRange(14, 1.4)
	}
	
	// Fair trend: hybrid
	if trendStrength > 0.55 {
		return hybridRange(16, 1.4)
	}
	
	// Weak trend
	if trendStrength > 0.35 {
		return medianBasedRange(stats.values, 18, 1.3)
	}
	
	// No clear trend
	return medianBasedRange(stats.values, 20, 1.4)
}

// Calculate how well data fits a linear trend (R-squared)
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
	
	// Calculate regression line
	m := (nf*stats.sumXY - sumX*stats.sumY) / denominator
	meanY := stats.sumY / nf
	meanX := sumX / nf
	b := meanY - m*meanX
	
	// Calculate R-squared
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
	
	rSquared := 1 - (ssRes / ssTot)
	return math.Max(0, rSquared)
}

// Regression-based prediction with aggressive tight margins
func regressionBasedRange(baseMargin int, stdDevMultiplier float64) (int, int) {
	n := stats.count
	nf := float64(n)
	xNext := nf
	
	sumX := nf * (nf - 1) / 2
	sumX2 := nf * (nf - 1) * (2*nf - 1) / 6
	
	denominator := nf*sumX2 - sumX*sumX
	m := (nf*stats.sumXY - sumX*stats.sumY) / denominator
	meanY := stats.sumY / nf
	meanX := sumX / nf
	b := meanY - m*meanX
	
	predicted := m*xNext + b
	
	// Calculate standard deviation of residuals
	var sumSqResid float64
	for i := 0; i < n; i++ {
		xi := float64(i)
		predictedI := m*xi + b
		residual := float64(stats.values[i]) - predictedI
		sumSqResid += residual * residual
	}
	stdDev := math.Sqrt(sumSqResid / nf)
	
	// Use tight margin based on std dev
	margin := stdDev * stdDevMultiplier
	
	// Minimum margin for safety
	margin = math.Max(margin, float64(baseMargin))
	
	// Check recent stability (last 50 points) for even tighter bounds
	recentStart := int(math.Max(0, float64(n-50)))
	if n-recentStart > 15 {
		var recentSqResid float64
		for i := recentStart; i < n; i++ {
			xi := float64(i)
			predictedI := m*xi + b
			residual := float64(stats.values[i]) - predictedI
			recentSqResid += residual * residual
		}
		recentStdDev := math.Sqrt(recentSqResid / float64(n-recentStart))
		
		// If very stable recently, tighten aggressively
		if recentStdDev < stdDev*0.7 {
			recentMargin := recentStdDev * stdDevMultiplier
			margin = math.Max(float64(baseMargin)*0.8, recentMargin)
		} else if recentStdDev > stdDev*1.3 {
			// Less stable - use recent std dev
			recentMargin := recentStdDev * stdDevMultiplier
			margin = math.Max(margin, recentMargin)
		}
	}
	
	// Cap at reasonable maximum
	maxMargin := float64(baseMargin) * 2.5
	margin = math.Min(margin, maxMargin)
	
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

// Median-based prediction with tight margins
func medianBasedRange(arr []int, baseMargin int, stdDevMultiplier float64) (int, int) {
	if len(arr) == 0 {
		return 1, 100
	}
	
	// Use recent data (last 100 points or all)
	recentSize := 100
	start := 0
	if len(arr) > recentSize {
		start = len(arr) - recentSize
	}
	recent := arr[start:]
	
	// Calculate median and MAD
	median := calculateMedian(recent)
	mad := calculateMAD(recent, median)
	
	// Convert MAD to standard deviation
	estimatedStdDev := 1.4826 * float64(mad)
	
	// Tight margin
	margin := estimatedStdDev * stdDevMultiplier
	
	// Ensure minimum
	margin = math.Max(margin, float64(baseMargin))
	
	// Cap maximum
	maxMargin := float64(baseMargin) * 2.0
	margin = math.Min(margin, maxMargin)
	
	low := max(1, median-int(margin))
	up := median + int(margin)
	
	return low, up
}

// Hybrid approach with tight margins
func hybridRange(baseMargin int, stdDevMultiplier float64) (int, int) {
	n := stats.count
	nf := float64(n)
	xNext := nf
	
	// Get regression prediction
	sumX := nf * (nf - 1) / 2
	sumX2 := nf * (nf - 1) * (2*nf - 1) / 6
	denominator := nf*sumX2 - sumX*sumX
	m := (nf*stats.sumXY - sumX*stats.sumY) / denominator
	meanY := stats.sumY / nf
	meanX := sumX / nf
	b := meanY - m*meanX
	regressionPred := m*xNext + b
	
	// Calculate regression std dev
	var sumSqResid float64
	for i := 0; i < n; i++ {
		xi := float64(i)
		predictedI := m*xi + b
		residual := float64(stats.values[i]) - predictedI
		sumSqResid += residual * residual
	}
	regStdDev := math.Sqrt(sumSqResid / nf)
	
	// Get median prediction
	recentSize := 80
	start := 0
	if len(stats.values) > recentSize {
		start = len(stats.values) - recentSize
	}
	recent := stats.values[start:]
	medianPred := float64(calculateMedian(recent))
	mad := calculateMAD(recent, int(medianPred))
	medStdDev := 1.4826 * float64(mad)
	
	// Weighted average - favor regression slightly
	predicted := 0.6*regressionPred + 0.4*medianPred
	
	// Use minimum of std devs for tighter bounds
	stdDev := math.Min(regStdDev, medStdDev)
	margin := stdDev * stdDevMultiplier
	
	// Ensure minimum and cap maximum
	margin = math.Max(margin, float64(baseMargin))
	margin = math.Min(margin, float64(baseMargin)*2.2)
	
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

func calculateMedian(arr []int) int {
	if len(arr) == 0 {
		return 0
	}
	
	sorted := make([]int, len(arr))
	copy(sorted, arr)
	sort.Ints(sorted)
	
	n := len(sorted)
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2] + sorted[n/2-1]) / 2
}

// Median Absolute Deviation
func calculateMAD(arr []int, median int) int {
	if len(arr) == 0 {
		return 0
	}
	
	deviations := make([]int, len(arr))
	for i, val := range arr {
		deviations[i] = abs(val - median)
	}
	
	return calculateMedian(deviations)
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