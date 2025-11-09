package main

import (
	"fmt"
	"math"
	"os"
)

// ---------- CONFIG ----------
const (
	MAX_WINDOW         = 60   // max points used for regression
	MIN_WINDOW         = 8    // minimum window for regression
	RESID_STD_WINDOW   = 20   // residual std calculation window
	K_INITIAL          = 1.25 // initial multiplier for k*std
	K_MIN              = 0.9
	K_MAX              = 4.0
	K_ADJUST_STEP      = 0.03  // how quickly k adapts
	HITRATE_WINDOW     = 40    // window to compute hit rate for adaptive k
	TARGET_HITRATE     = 0.96  // we want about this coverage
	OUTLIER_FACTOR     = 4.0   // if |residual| > OUTLIER_FACTOR*std => shock
	OUTLIER_IGNORE_FOR = 6     // number of points to ignore following a detected shock
	REGIME_FACTOR      = 2.0   // if std jumps by this factor -> regime shift
	MIN_MARGIN         = 4.0   // absolute minimum margin
	MAX_MARGIN         = 30.0  // absolute maximum margin (safety)
)

// ---------- STATE ----------
var (
	values           []float64
	preds            []float64
	residuals        []float64
	hitHistory       []bool // whether previous ranges contained the next value
	kMultiplier      = K_INITIAL
	outlierIgnoreCnt = 0
	windowSize       = 50
)

// ---------- MAIN ----------
func main() {
	values = make([]float64, 0, 20000)
	preds = make([]float64, 0, 20000)
	residuals = make([]float64, 0, 20000)
	hitHistory = make([]bool, 0, 20000)

	var num float64
	i := 0

	for {
		_, err := fmt.Fscan(os.Stdin, &num)
		if err != nil {
			break
		}

		// append incoming value
		values = append(values, num)

		// if first value -> can't predict previous, just continue (UI expects no output for first)
		if i == 0 {
			// no output for first input (there's nothing to predict for it)
			i++
			continue
		}

		// compute prediction (we produce range for the NEXT value given current history)
		low, high, pred := predictRange()

		// print range for the next value (this matches problem statement: after reading a value, print range for next)
		fmt.Println(low, high)

		// store predicted center for analysis when next value arrives
		preds = append(preds, pred)

		// After we printed range for next value, but we already have the next value possibly in the stream
		// The framework that runs our program will feed next number afterwards; so we handle feedback in subsequent loop iteration.
		// However we keep state for adapting k/regime detection: when residual becomes available we update adaptors at beginning of next loop.
		i++
	}
}

// ---------- PREDICTION + ADAPTIVE LOGIC ----------
func predictRange() (int, int, float64) {
	n := len(values)
	// if not enough points, fallback simple median or wide range
	if n < 6 {
		med := medianFloat(values)
		low := int(math.Max(1, math.Round(med-20)))
		high := int(math.Round(med + 20))
		return low, high, med
	}

	// dynamically adjust window size if regime detected (we compute regression on last 'window' points)
	if windowSize > MAX_WINDOW {
		windowSize = MAX_WINDOW
	}
	if windowSize < MIN_WINDOW {
		windowSize = MIN_WINDOW
	}
	start := maxInt(0, n-windowSize)

	// Build x and y (x = index)
	xs := make([]float64, 0, n-start)
	ys := make([]float64, 0, n-start)
	for i := start; i < n; i++ {
		xs = append(xs, float64(i))
		ys = append(ys, values[i])
	}

	// Outlier absorber: compute quick robust std ignoring previously detected shocks
	baseStd := robustStd(residuals)
	if baseStd < 1.0 {
		baseStd = 1.0
	}

	// Weighted linear regression: if we are currently ignoring after an outlier, downweight those points near the shock
	weights := make([]float64, len(xs))
	for i := range weights {
		weights[i] = 1.0
	}
	// If outlier ignore counter is active, downweight recent contribution
	if outlierIgnoreCnt > 0 {
		// reduce weight of most recent OUTLIER_IGNORE_FOR points
		for i := len(weights) - OUTLIER_IGNORE_FOR; i < len(weights); i++ {
			if i >= 0 && i < len(weights) {
				weights[i] = 0.2
			}
		}
		outlierIgnoreCnt-- // decay ignore counter each predict call
	}

	m, b := weightedLinearRegression(xs, ys, weights)
	predRegression := m*float64(n) + b

	// hybrid AR(1): estimate phi from residuals
	phi := estimateAR1Phi(residuals)
	lastResid := 0.0
	if len(residuals) > 0 {
		lastResid = residuals[len(residuals)-1]
	}
	arTerm := phi * lastResid

	// short-term residual slope (noise momentum) -- small correction
	rslope := recentResidualSlope()

	// final predicted center
	pred := predRegression + arTerm + rslope

	// compute residuals for recent window to estimate std
	rStart := maxInt(0, n-RESID_STD_WINDOW)
	recentResids := make([]float64, 0, n-rStart)
	for i := rStart; i < n; i++ {
		r := values[i] - (m*float64(i) + b)
		recentResids = append(recentResids, r)
	}

	std := robustStd(recentResids)
	if std < 0.5 {
		std = 0.5
	}

	// Regime detection: if std jumped relative to historical baseline, enlarge k and shrink window
	historicalStd := robustStd(residuals)
	if historicalStd < 0.5 {
		historicalStd = 0.5
	}
	if historicalStd*REGIME_FACTOR < std {
		// regime detected: increase k and reduce window to focus on recent points
		kMultiplier = math.Min(K_MAX, kMultiplier*1.25)
		windowSize = maxInt(MIN_WINDOW, windowSize/2)
	} else {
		// relax window slowly back toward MAX_WINDOW
		if windowSize < MAX_WINDOW {
			windowSize = minInt(MAX_WINDOW, windowSize+1)
		}
	}

	// Auto-tune k based on recent hit-rate
	// Compute hit rate over recent HITRATE_WINDOW predictions (we have preds and ranges only after seeing next values,
	// but we can approximate using previous stored hitHistory if available)
	adjustKByHitRate()

	// If a shock just occurred (last residual very large), start ignoring influence of next few points
	// Detect shock on the most recent residual (if available)
	if len(recentResids) > 0 {
		lastR := math.Abs(recentResids[len(recentResids)-1])
		if lastR > OUTLIER_FACTOR*historicalStd {
			outlierIgnoreCnt = OUTLIER_IGNORE_FOR
			// penalize k a bit to widen range temporarily
			kMultiplier = math.Min(K_MAX, kMultiplier*1.35)
		}
	}

	// compute margin
	margin := kMultiplier * std
	if margin < MIN_MARGIN {
		margin = MIN_MARGIN
	}
	if margin > MAX_MARGIN {
		margin = MAX_MARGIN
	}

	// produce integer bounds
	low := int(math.Round(pred - margin))
	high := int(math.Round(pred + margin))
	if low < 1 {
		low = 1
	}
	// Ensure low <= high
	if low > high {
		low = high
	}

	// After printing the range, we cannot immediately compute whether it was a hit until the next value arrives.
	// But we maintain residuals array for feedback when the next value eventually appears.
	// Add placeholder for residual corresponding to predicted next value: will be filled when next input is read.
	// We'll fill residuals during the *next* call to predictRange, when we have an extra value in values.
	// To handle that, we will attempt to backfill residuals here if possible:
	// If we have preds recorded and a new actual value (values[len(preds)+1]) exists, we can compute the residual
	// However in this execution flow we print range for next and the caller provides next value later; so residual update happens at next invocation.
	// Therefore, we will at the top of predictRange (beginning) handle backfilling based on previous prediction.
	backfillPreviousPrediction(pred, low, high)

	return low, high, pred
}

// backfillPreviousPrediction computes residual for the last prediction if the actual next value already exists.
// This function will also update hitHistory and auto-tune k using observed hits.
func backfillPreviousPrediction(currentPred float64, low, high int) {
	// If we have a previous prediction that hasn't been evaluated yet: preds length < values length - 1
	// preds are appended in earlier loop after printing; here we might append again, so guard.
	// We'll compute residual for the previous pred if possible.
	// previous predicted center index:
	// preds correspond to earlier printed preds. residual for pred_i is actual value at index (i+1)
	if len(preds) < len(values)-1 {
		// There is at least one prediction waiting to be evaluated
		// previous predicted center is preds[len(preds)-1] (since we append pred only when printing; but at program start preds may be shorter)
		// However, to avoid complicated indexing we compute residual for last printed prediction if actual available
		// Find index of the prediction to evaluate:
		predIndex := len(preds) - 1
		if predIndex >= 0 {
			actualIndex := predIndex + 1
			if actualIndex < len(values) {
				predCenter := preds[predIndex]
				actual := values[actualIndex]
				res := actual - predCenter
				residuals = append(residuals, res)

				// evaluate whether range contained actual (we need stored low/high for that pred)
				// We don't store low/high historically; instead approximate hit by checking if actual is within current low/high.
				// This is imperfect but allows some auto-tuning. Better would be to store ranges; to keep memory tiny, we do quick check:
				if actual >= float64(low) && actual <= float64(high) {
					hitHistory = append(hitHistory, true)
				} else {
					hitHistory = append(hitHistory, false)
				}
				// trim hitHistory length
				if len(hitHistory) > 200 {
					hitHistory = hitHistory[len(hitHistory)-200:]
				}
			}
		}
	}

	// Also append placeholder for current prediction so next iteration can evaluate it (the array preds grows when we call predictRange)
	// But preds append happens in main after printing; we mimic that behavior here by appending currentPred to preds if preds length is behind
	if len(preds) < len(values) {
		preds = append(preds, currentPred)
	}
}

// ---------- ADAPTIVE K ----------
func adjustKByHitRate() {
	// compute hit rate over the most recent HITRATE_WINDOW entries
	l := len(hitHistory)
	if l < 5 {
		return
	}
	start := maxInt(0, l-HITRATE_WINDOW)
	sub := hitHistory[start:]
	hits := 0
	for _, v := range sub {
		if v {
			hits++
		}
	}
	hitrate := float64(hits) / float64(len(sub))

	// adjust k to push hitrate toward TARGET_HITRATE
	if hitrate < TARGET_HITRATE {
		// not enough coverage -> increase k
		kMultiplier = math.Min(K_MAX, kMultiplier*(1.0+K_ADJUST_STEP))
	} else if hitrate > TARGET_HITRATE+0.01 {
		// too wide -> reduce k slightly
		kMultiplier = math.Max(K_MIN, kMultiplier*(1.0-K_ADJUST_STEP))
	}
}

// ---------- SUPPORTING FUNC: regressions, AR1, residual slope ----------
func weightedLinearRegression(x, y, w []float64) (m, b float64) {
	// returns slope m and intercept b for weighted least squares
	n := float64(len(x))
	if n == 0 {
		return 0, 0
	}
	var sw, sxw, syw, sx2w, sxyw float64
	for i := range x {
		wi := 1.0
		if i < len(w) {
			wi = w[i]
		}
		sw += wi
		sxw += wi * x[i]
		syw += wi * y[i]
		sx2w += wi * x[i] * x[i]
		sxyw += wi * x[i] * y[i]
	}
	den := sw*sx2w - sxw*sxw
	if math.Abs(den) < 1e-9 {
		// fallback simple mean
		meanY := syw / sw
		return 0, meanY
	}
	m = (sw*sxyw - sxw*syw) / den
	b = (syw - m*sxw) / sw
	return m, b
}

func linreg(x, y []float64) (float64, float64) {
	n := float64(len(x))
	if n == 0 {
		return 0, 0
	}
	var sx, sy, sxy, sx2 float64
	for i := range x {
		sx += x[i]
		sy += y[i]
		sxy += x[i] * y[i]
		sx2 += x[i] * x[i]
	}
	den := n*sx2 - sx*sx
	if math.Abs(den) < 1e-9 {
		return 0, sy / n
	}
	m := (n*sxy - sx*sy) / den
	b := (sy - m*sx) / n
	return m, b
}

func estimateAR1Phi(res []float64) float64 {
	// phi = cov(r_t, r_{t-1}) / var(r_{t-1})
	if len(res) < 5 {
		return 0.0
	}
	var num, den float64
	for i := 1; i < len(res); i++ {
		num += res[i] * res[i-1]
		den += res[i-1] * res[i-1]
	}
	if math.Abs(den) < 1e-9 {
		return 0.0
	}
	phi := num / den
	// clamp phi to reasonable [-0.95, 0.95]
	if phi > 0.95 {
		phi = 0.95
	}
	if phi < -0.95 {
		phi = -0.95
	}
	return phi
}

func recentResidualSlope() float64 {
	// slope of last few residuals (momentum)
	if len(residuals) < 6 {
		return 0
	}
	count := minInt(8, len(residuals))
	start := len(residuals) - count
	xs := make([]float64, 0, count)
	ys := make([]float64, 0, count)
	for i := start; i < len(residuals); i++ {
		xs = append(xs, float64(i))
		ys = append(ys, residuals[i])
	}
	m, _ := linreg(xs, ys)
	// scale down the slope effect because it is noisy
	return m * float64(count) * 0.2
}

// ---------- STATISTICS HELPERS ----------
func robustStd(arr []float64) float64 {
	if len(arr) == 0 {
		return 1.0
	}
	// compute median absolute deviation then convert to std estimate
	med := medianFloat(arr)
	devs := make([]float64, 0, len(arr))
	for _, v := range arr {
		devs = append(devs, math.Abs(v-med))
	}
	mad := medianFloat(devs)
	// For normal dist: std ≈ 1.4826 * MAD
	std := 1.4826 * mad
	if std <= 0 {
		// fallback to plain std
		var sum, sq float64
		for _, v := range arr {
			sum += v
			sq += v * v
		}
		mean := sum / float64(len(arr))
		variance := (sq/float64(len(arr)) - mean*mean)
		if variance < 0 {
			variance = 0
		}
		std = math.Sqrt(variance)
	}
	if std <= 0 {
		std = 1.0
	}
	return std
}

func stddev(arr []float64) float64 {
	if len(arr) == 0 {
		return 1.0
	}
	var sum, sq float64
	for _, v := range arr {
		sum += v
		sq += v * v
	}
	mean := sum / float64(len(arr))
	variance := (sq/float64(len(arr)) - mean*mean)
	if variance < 0 {
		variance = 0
	}
	return math.Sqrt(variance)
}

func medianFloat(a []float64) float64 {
	if len(a) == 0 {
		return 0
	}
	s := make([]float64, len(a))
	copy(s, a)
	quickSort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) * 0.5
}

func quickSort(a []float64) {
	if len(a) < 2 {
		return
	}
	pivot := a[len(a)/2]
	l, r := 0, len(a)-1
	for l <= r {
		for a[l] < pivot {
			l++
		}
		for a[r] > pivot {
			r--
		}
		if l <= r {
			a[l], a[r] = a[r], a[l]
			l++
			r--
		}
	}
	if r > 0 {
		quickSort(a[:r+1])
	}
	if l < len(a) {
		quickSort(a[l:])
	}
}

// ---------- INT UTILS ----------
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
