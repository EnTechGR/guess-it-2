package main

import (
    "fmt"
    "math"
    "os"
)

var values []float64

func main() {
    values = make([]float64, 0, 20000)

    var num float64
    i := 0

    for {
        _, err := fmt.Fscan(os.Stdin, &num)
        if err != nil {
            break
        }

        values = append(values, num)

        if i == 0 {
            // first number has no preceding prediction
            i++
            continue
        }

        low, high := predictRange()
        fmt.Println(low, high)

        i++
    }
}

// ======================================
// CORE PREDICTOR
// ======================================
func predictRange() (int, int) {
    n := len(values)
    if n < 6 {
        return quickMedianRange(20)
    }

    // sliding window = last 50 points
    window := 50
    start := max(0, n-window)

    xs := make([]float64, 0, n-start)
    ys := make([]float64, 0, n-start)

    for i := start; i < n; i++ {
        xs = append(xs, float64(i))
        ys = append(ys, values[i])
    }

    m, b := linreg(xs, ys)
    pred := m*float64(n) + b

    // residuals over last 20 points
    rstart := max(0, n-20)
    resids := make([]float64, 0, n-rstart)
    for i := rstart; i < n; i++ {
        r := values[i] - (m*float64(i) + b)
        resids = append(resids, r)
    }

    std := stddev(resids)
    if std < 2 {
        std = 2 // guard against near-zero division
    }

    // small adaptive envelope
    k := 1.22
    margin := k * std
    if margin < 6 {
        margin = 6
    }
    if margin > 16 {
        margin = 16
    }

    // short-term residual trend slope (bias correction)
    rslope := recentResidualSlope()
    pred += rslope

    low := int(math.Round(pred - margin))
    high := int(math.Round(pred + margin))
    if low < 1 {
        low = 1
    }

    return low, high
}

// ======================================
// residual slope of last 8 points (noise momentum)
// ======================================
func recentResidualSlope() float64 {
    n := len(values)
    if n < 10 {
        return 0
    }

    count := 8
    if count > n {
        count = n - 2
    }
    start := n - count

    xs := make([]float64, 0, count)
    ys := make([]float64, 0, count)

    // reuse linear model
    // not expensive
    m, b := linregX()
    for i := start; i < n; i++ {
        pred := m*float64(i) + b
        res := values[i] - pred
        xs = append(xs, float64(i))
        ys = append(ys, res)
    }

    rm, _ := linreg(xs, ys)
    return rm
}

// helper small regression using full values (stable)
func linregX() (float64, float64) {
    n := len(values)
    xs := make([]float64, n)
    ys := values
    for i := 0; i < n; i++ {
        xs[i] = float64(i)
    }
    return linreg(xs, ys)
}

// ======================================
// quick helpers
// ======================================
func quickMedianRange(m int) (int, int) {
    med := median(values)
    low := int(med) - m
    if low < 1 {
        low = 1
    }
    return low, int(med) + m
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
    denom := n*sx2 - sx*sx
    if denom == 0 {
        return 0, sy / n
    }

    m := (n*sxy - sx*sy) / denom
    b := (sy - m*sx) / n
    return m, b
}

func stddev(arr []float64) float64 {
    if len(arr) == 0 {
        return 6
    }
    var sum, sq float64
    for _, v := range arr {
        sum += v
        sq += v * v
    }
    n := float64(len(arr))
    mean := sum / n
    variance := (sq / n) - (mean * mean)
    if variance < 0 {
        return 4
    }
    return math.Sqrt(variance)
}

func median(arr []float64) float64 {
    s := make([]float64, len(arr))
    copy(s, arr)
    quicksort(s)
    n := len(s)
    if n%2 == 1 {
        return s[n/2]
    }
    return (s[n/2-1] + s[n/2]) * 0.5
}

// simple quicksort
func quicksort(a []float64) {
    if len(a) < 2 {
        return
    }
    pivot := a[len(a)/2]
    l := 0
    r := len(a) - 1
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
    quicksort(a[:r+1])
    quicksort(a[l:])
}

func max(a,b int) int {
    if a > b { return a }
    return b
}
