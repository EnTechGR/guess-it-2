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
	
	// Very early stage: moderate confidence
	if n < 8 {
		return medianBasedRange(stats.values, 35, 0.75)
	}
	
	if n < 20 {
		return medianBasedRange(stats.values, 28, 0.80)
	}
	
	// Calculate linear trend strength
	trendStrength := calculateTrendStrength()
	
	// Very strong linear trend: high confidence, smaller range
	if trendStrength > 0.92 && n > 50 {
		return regressionBasedRange(15, 0.88)
	}
	
	// Strong linear trend: good confidence
	if trendStrength > 0.85 && n > 30 {
		return regressionBasedRange(18, 0.85)
	}
	
	// Good trend: moderate confidence
	if trendStrength > 0.75 && n > 25 {
		return regressionBasedRange(22, 0.82)
	}
	
	// Moderate trend: hybrid with balanced confidence
	if trendStrength > 0.6 {
		return hybridRange(25, 0.80)
	}
	
	// Weak trend: median-based with safe range
	if trendStrength > 0.4 {
		return medianBasedRange(stats.values, 28, 0.78)
	}
	
	// No trend: safe median approach
	return medianBasedRange(stats.values, 32, 0.75)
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

// Regression-based prediction with confidence-based margin
// targetConfidence: 0.85 = target 85% success rate for optimal scoring
func regressionBasedRange(baseMargin int, targetConfidence float64) (int, int) {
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
	
	// Confidence-based margin: 
	// 0.75 confidence ≈ 1.15 std devs
	// 0.80 confidence ≈ 1.28 std devs
	// 0.85 confidence ≈ 1.44 std devs
	// 0.90 confidence ≈ 1.64 std devs
	confidenceMultiplier := confidenceToStdDev(targetConfidence)
	margin := math.Max(float64(baseMargin), stdDev*confidenceMultiplier)
	
	// Check recent stability (last 60 points)
	recentStart := int(math.Max(0, float64(n-60)))
	if n-recentStart > 15 {
		var recentSqResid float64
		for i := recentStart; i < n; i++ {
			xi := float64(i)
			predictedI := m*xi + b
			residual := float64(stats.values[i]) - predictedI
			recentSqResid += residual * residual
		}
		recentStdDev := math.Sqrt(recentSqResid / float64(n-recentStart))
		
		// Adapt based on recent behavior
		if recentStdDev < stdDev*0.75 {
			// More stable recently - tighten slightly
			margin = math.Max(float64(baseMargin)*0.9, recentStdDev*confidenceMultiplier)
		} else if recentStdDev > stdDev*1.25 {
			// Less stable recently - widen slightly
			margin = math.Max(margin, recentStdDev*confidenceMultiplier*1.1)
		}
	}
	
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

// Median-based prediction with confidence targeting
func medianBasedRange(arr []int, baseMargin int, targetConfidence float64) (int, int) {
	if len(arr) == 0 {
		return 1, 100
	}
	
	// Use recent data (last 120 points or all)
	recentSize := 120
	start := 0
	if len(arr) > recentSize {
		start = len(arr) - recentSize
	}
	recent := arr[start:]
	
	// Calculate median and MAD (Median Absolute Deviation)
	median := calculateMedian(recent)
	mad := calculateMAD(recent, median)
	
	// MAD to standard deviation conversion: σ ≈ 1.4826 * MAD
	estimatedStdDev := 1.4826 * float64(mad)
	
	// Use confidence-based margin
	confidenceMultiplier := confidenceToStdDev(targetConfidence)
	margin := math.Max(float64(baseMargin), estimatedStdDev*confidenceMultiplier)
	
	// Cap the margin
	margin = math.Min(margin, float64(baseMargin)*1.6)
	
	low := max(1, median-int(margin))
	up := median + int(margin)
	
	return low, up
}

// Hybrid: combine regression trend with median stability
func hybridRange(baseMargin int, targetConfidence float64) (int, int) {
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
	recentSize := 100
	start := 0
	if len(stats.values) > recentSize {
		start = len(stats.values) - recentSize
	}
	recent := stats.values[start:]
	medianPred := float64(calculateMedian(recent))
	mad := calculateMAD(recent, int(medianPred))
	medStdDev := 1.4826 * float64(mad)
	
	// Weighted average
	predicted := 0.6*regressionPred + 0.4*medianPred
	
	// Use average of both std devs
	avgStdDev := (regStdDev + medStdDev) / 2
	confidenceMultiplier := confidenceToStdDev(targetConfidence)
	margin := math.Max(float64(baseMargin), avgStdDev*confidenceMultiplier)
	
	low := int(math.Max(1, predicted-margin))
	up := int(predicted + margin)
	
	return low, up
}

// Convert target confidence level to standard deviation multiplier
func confidenceToStdDev(confidence float64) float64 {
	// Approximate inverse of normal CDF for symmetric intervals
	// These are empirically tuned for score optimization
	switch {
	case confidence >= 0.90:
		return 1.64 // ~90% coverage
	case confidence >= 0.85:
		return 1.44 // ~85% coverage
	case confidence >= 0.80:
		return 1.28 // ~80% coverage
	case confidence >= 0.75:
		return 1.15 // ~75% coverage
	default:
		return 1.0 // ~68% coverage
	}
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