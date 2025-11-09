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
	
	// Early stage: use median-based approach
	if n < 20 {
		return medianBasedRange(stats.values, 60)
	}
	
	// Calculate linear trend strength
	trendStrength := calculateTrendStrength()
	
	// Strong linear trend: use regression with tight bounds
	if trendStrength > 0.85 && n > 50 {
		return regressionBasedRange(25)
	}
	
	// Moderate trend: hybrid approach
	if trendStrength > 0.6 {
		return hybridRange(35)
	}
	
	// Weak or no trend: use median-based approach
	return medianBasedRange(stats.values, 45)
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

// Regression-based prediction
func regressionBasedRange(baseMargin int) (int, int) {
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
	
	// Adaptive margin based on recent stability
	margin := float64(baseMargin)
	
	// Check last 100 points for stability
	recentStart := int(math.Max(0, float64(n-100)))
	if n-recentStart > 10 {
		var recentSqResid float64
		for i := recentStart; i < n; i++ {
			xi := float64(i)
			predictedI := m*xi + b
			residual := float64(stats.values[i]) - predictedI
			recentSqResid += residual * residual
		}
		recentStdDev := math.Sqrt(recentSqResid / float64(n-recentStart))
		
		// Adjust margin based on recent vs overall stability
		if recentStdDev < stdDev*0.8 {
			margin *= 0.9 // More stable recently
		} else if recentStdDev > stdDev*1.2 {
			margin *= 1.2 // Less stable recently
		}
	}
	
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

// Median-based prediction with outlier filtering
func medianBasedRange(arr []int, margin int) (int, int) {
	if len(arr) == 0 {
		return 1, 100
	}
	
	// Use recent data for better accuracy (last 200 points or all)
	recentSize := 200
	start := 0
	if len(arr) > recentSize {
		start = len(arr) - recentSize
	}
	recent := arr[start:]
	
	median := calculateMedian(filterOutliers(recent))
	
	// Adaptive margin based on data variability
	adaptiveMargin := margin
	if len(arr) > 100 {
		iqr := calculateIQR(recent)
		if iqr < 100 {
			adaptiveMargin = int(float64(margin) * 0.8)
		} else if iqr > 300 {
			adaptiveMargin = int(float64(margin) * 1.2)
		}
	}
	
	low := max(1, median-adaptiveMargin)
	up := median + adaptiveMargin
	
	return low, up
}

// Hybrid: combine regression trend with median stability
func hybridRange(baseMargin int) (int, int) {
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
	
	// Get median prediction
	recentSize := 150
	start := 0
	if len(stats.values) > recentSize {
		start = len(stats.values) - recentSize
	}
	recent := stats.values[start:]
	medianPred := float64(calculateMedian(filterOutliers(recent)))
	
	// Weighted average (favor regression slightly)
	predicted := 0.6*regressionPred + 0.4*medianPred
	
	margin := float64(baseMargin)
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

func filterOutliers(arr []int) []int {
	if len(arr) <= 10 {
		return arr
	}
	
	sorted := make([]int, len(arr))
	copy(sorted, arr)
	sort.Ints(sorted)
	
	q1Index := len(sorted) / 4
	q3Index := 3 * len(sorted) / 4
	q1 := sorted[q1Index]
	q3 := sorted[q3Index]
	iqr := q3 - q1
	
	lowerBound := q1 - int(1.5*float64(iqr))
	upperBound := q3 + int(1.5*float64(iqr))
	
	var filtered []int
	for _, num := range arr {
		if num >= lowerBound && num <= upperBound {
			filtered = append(filtered, num)
		}
	}
	
	if len(filtered) == 0 {
		return arr
	}
	
	return filtered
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

func calculateIQR(arr []int) int {
	if len(arr) < 4 {
		return 100
	}
	
	sorted := make([]int, len(arr))
	copy(sorted, arr)
	sort.Ints(sorted)
	
	q1 := sorted[len(sorted)/4]
	q3 := sorted[3*len(sorted)/4]
	
	return q3 - q1
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}