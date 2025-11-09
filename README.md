✅ **Guess-It-2 — Forecasting Range Predictor**
==============================================

📌 Overview
-----------

**Guess-It-2** is a streaming forecasting challenge where the program receives a continuous sequence of integers via standard input (stdin).After each value is received, the program must immediately output a **range** (lower bound, upper bound) predicting where the **next** integer will lie.

The scoring system rewards:

*   **correct** predictions (next value falls inside predicted range),
    
*   **tight** bounds (smaller intervals score higher).
    

This project focuses on **applied statistics**, **adaptive modeling**, and real-time reaction to noisy, non-stationary data.

🎯 Objectives
-------------

*   Predict a **confidence interval** for the next streamed integer.
    
*   Adjust dynamically to:
    
    *   trends,
        
    *   volatility changes,
        
    *   sudden spikes (outliers),
        
    *   pattern regime shifts.
        
*   Maintain performance over thousands of data points.

🧠 Key Concepts Used
--------------------

This solves the problem using a hybrid statistical model:

| Technique                    | Purpose                                      |
| ---------------------------- | -------------------------------------------- |
| Weighted Linear Regression   | Captures slope/trend of the data             |
| AR(1) Residual Model         | Captures short-term autocorrelation in noise |
| Median Absolute Deviation    | Robust volatility estimator                  |
| Outlier Shock Absorber       | Prevents spikes from skewing regression      |
| Regime Shift Detection       | Notifies when volatility suddenly increases  |
| Auto-tuning Range Multiplier | Keeps hit-rate near optimal                  |

⚙️ Algorithm Design
-------------------

### 1\. **Weighted Linear Regression**

A sliding window (up to 60 values) is used to estimate:
```bash
y = m*x + b
```
Recent values are more heavily weighted.

### 2\. **AR(1) Residual Model**

Compute residuals:
```bash
r_t = y_actual - y_predicted

```

Estimate autocorrelation (phi):
```bash
phi = Cov(r_t, r_{t-1}) / Var(r_{t-1})

```

Short-term noise momentum:
```bash
pred += phi * last_residual

```

### 3\. **Residual Slope Adjustment**

Residuals often trend before shifts occur.

We measure residual slope and add a small corrective term.

### 4\. **Volatility Estimation (MAD)**

Uses robust statistic:
```bash
std ≈ 1.4826 * median(|residual - median|)
```
MAD is stable under noise.

### 5\. **Outlier Shock Absorber**

When residual exceeds:
```bash
|r| > OUTLIER_FACTOR * std
```
For the next OUTLIER\_IGNORE\_FOR samples:

*   regression down-weights those points,
    
*   range margin increases.

### 6\. **Regime Shift Detection**

When recent volatility > historical volatility × factor:

*   Increase margin multiplier k
    
*   Shrink regression window to react faster
    

This addresses jumps such as:

*   new sinusoid amplitude
    
*   step changes
    
*   phase flips
    

### 7\. **Adaptive Auto-Tuning**

Track hit-rate of recent HITRATE\_WINDOW predictions:

*   If coverage too low → widen intervals (increase k)
    
*   If too high → tighten intervals (decrease k)
    

Maintains performance close to ideal.

🔐 Stability Safeguards
-----------------------

*   Minimum margin
    
*   Maximum margin cap
    
*   Window bounds
    
*   Phi clamp: \[-0.95, +0.95\]
    
*   Non-zero fallback std
    

These prevent runaway divergence.

📦 **Folder Layout (Required for Tester)**
```bash
student/
   main.go
   script.sh
```
script.sh must be executable and contain:
```bash
#!/bin/sh
go run ./student/main.go
```

🚀 **Performance Characteristics**
| Behavior            | Effect                               |
| ------------------- | ------------------------------------ |
| Gradual trend       | Regression fits well, small ranges   |
| Periodic components | AR(1) stabilizes prediction          |
| Sudden spikes       | Shock absorber prevents catastrophe  |
| Regime changes      | Tight window re-focuses recent trend |
| High noise burst    | Range auto-widens temporarily        |

✅ Edge Cases Handled
--------------------

*   Very first inputs → median fallback
    
*   Zero variance → std fallback
    
*   Data discontinuities
    
*   Outlier clusters
    
*   Confidence decay during shocks

🔧 **Tunable Parameters**
---------------------

Located at the top of main.go:
```bash
MAX_WINDOW
TARGET_HITRATE
OUTLIER_FACTOR
K_ADJUST_STEP
MIN_MARGIN
MAX_MARGIN
```

✨ Strengths of This Approach
----------------------------

*   Robust under extreme conditions
    
*   Adapts live
    
*   Fast (O(1) amortized)
    
*   Memory-efficient
    
*   Avoids catastrophic error accumulation
    

📉 When It Might Struggle
-------------------------

*   Perfectly random numbers (pure noise)
    
*   Extremely abrupt deterministic jumps every value
    
*   Very small datasets (<6 samples)
    

But even then, fallback heuristics keep ranges sane.

🧾 Dependencies
---------------

*   Standard Go library only 👍
    
*   No external imports
    

💻 Compatible with
------------------

*   Linux (CI tester)
    
*   macOS
    
*   Windows (local dev)
    

Go version 1.18+

🏆 Conclusion
-------------

This project demonstrates:

*   **Time-series forecasting**
    
*   **Dynamic statistical modeling**
    
*   **Robust streaming architectures**
    
*   **Adaptive hyperparameter tuning**
    

Beyond solving the challenge, it provides reusable components found in real-world systems:

*   anomaly detection,
    
*   sensor signal smoothing,
    
*   moving regression filters,
    
*   confidence interval estimation.
    

👋 Further Improvements (Optional)
----------------------------------

Consider integrating:

*   ARIMA residual correction
    
*   exponentially weighted regression
    
*   Bayesian interval shrinking
    
*   online clustering of volatility regimes

⚙️ Configuration Parameters Explained
=====================================

These constants control the behavior of the forecasting engine, including trend detection, volatility handling, and interval width adaptation.

MAX\_WINDOW = 60
----------------

**What it does:**Limits how many of the most recent points are used for linear regression trend estimation.

**Increase if:**

*   Trends are very stable
    
*   Noise level is consistently low
    

**Effect of increasing:**

*   Smoother regression
    
*   Slow to adapt to trend changes
    
*   Wider misses during sudden direction flips
    

**Decrease if:**

*   Trends shift frequently
    
*   Dataset shows oscillating patterns
    

**Risk of decreasing too much:**

*   Overfitting noise
    
*   Chaotic predictions
    

**Recommended:** 40–70

MIN\_WINDOW = 8
---------------

**What it does:**Minimum number of points required before regression is valid.

**Lowering it:**

*   Faster startup
    
*   Less stable estimation
    
*   Early volatility misinterpretation
    

**Increasing it:**

*   More reliable slope
    
*   Slow early-game locking
    

**Recommended:** 6–10

RESID\_STD\_WINDOW = 20
-----------------------

**What it does:**Number of recent residuals used to compute volatility (std/MAD).

**Increase effects:**

*   Smoother volatility
    
*   Slower reaction to real shifts
    

**Decrease effects:**

*   Responds faster to spikes
    
*   More jittery margin width
    

**Recommended:** 15–30

K\_INITIAL = 1.25
-----------------

**What it does:**Initial multiplier applied to residual standard deviation to form the prediction interval.

margin = k \* std

**Increasing it:**

*   Wider intervals
    
*   Higher hit-rate
    
*   Lower score because width penalizes
    

**Decreasing it:**

*   Tighter intervals
    
*   Risk missing during noise bursts
    

**Recommended:** 1.1–1.4

K\_MIN = 0.9
------------

**What it does:**Hard floor for auto-tuned k.

**If too low:**

*   Aggressive corner-cutting
    
*   Many misses on noisy segments
    

**If higher:**

*   Safer ranges
    
*   Possible underperformance by being too conservative
    

**Recommended:** 0.8–1.1

K\_MAX = 4.0
------------

**What it does:**Upper bound for auto-tuned k.

**If too high:**

*   Model can explode into overly wide ranges after shock
    
*   Score deteriorates
    

**If lower:**

*   Might fail to cover large jumps
    

**Recommended:** 2.5–5.0

K\_ADJUST\_STEP = 0.03
----------------------

**What it does:**Rate of change applied to k during auto-tuning.

**Increase it:**

*   Faster reaction
    
*   Risk oscillation instability
    

**Decrease it:**

*   Slow but smooth behavior
    
*   Sluggish response to trend drift
    

**Recommended:** 0.02–0.05

HITRATE\_WINDOW = 40
--------------------

**What it does:**Sliding window of recent predictions used to evaluate hit-rate.

**Increase it:**

*   Smoother estimate
    
*   Slow adaptation during changing regimes
    

**Decrease it:**

*   Fast feedback
    
*   Higher variance adjustment
    

**Recommended:** 30–60

TARGET\_HITRATE = 0.96
----------------------

**What it does:**Desired fraction of predictions covering the next value.

**Raise it (e.g., 0.97–0.99):**

*   Model widens intervals
    
*   Lower scoring efficiency
    

**Lower it (e.g., 0.93–0.94):**

*   Aggressive narrowing
    
*   Higher score _if_ noise is modest
    

**Recommended:** 0.95–0.97

OUTLIER\_FACTOR = 4.0
---------------------

**What it does:**Threshold multiplier for determining whether a residual is considered a shock.

Trigger if:

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   |residual| > OUTLIER_FACTOR * std   `

**Increase it:**

*   Fewer shocks detected
    
*   You may underreact to real jumps
    

**Decrease it:**

*   More frequent shock responses
    
*   Potentially unnecessary widening
    

**Recommended:** 3.5–5.0

OUTLIER\_IGNORE\_FOR = 6
------------------------

**What it does:**Number of datapoints to ignore or down-weight following a detected outlier.

**Increase it:**

*   Strong protection against shock aftershocks
    
*   Might ignore meaningful new trend information
    

**Decrease it:**

*   Quickly returns to normal
    
*   Risk whipsawing after a big spike
    

**Recommended:** 4–8

REGIME\_FACTOR = 2.0
--------------------

**What it does:**Determines when a volatility _regime shift_ is detected:

Plain textANTLR4BashCC#CSSCoffeeScriptCMakeDartDjangoDockerEJSErlangGitGoGraphQLGroovyHTMLJavaJavaScriptJSONJSXKotlinLaTeXLessLuaMakefileMarkdownMATLABMarkupObjective-CPerlPHPPowerShell.propertiesProtocol BuffersPythonRRubySass (Sass)Sass (Scss)SchemeSQLShellSwiftSVGTSXTypeScriptWebAssemblyYAMLXML`   recent_std > historical_std * REGIME_FACTOR   `

**Increase it:**

*   Less sensitive
    
*   Might miss real volatility transitions
    

**Decrease it:**

*   More frequent regime resets
    
*   Potential overreaction
    

**Recommended:** 1.7–2.5

MIN\_MARGIN = 4.0
-----------------

**What it does:**Hard minimum width for prediction intervals.

**Lowering below 3:**

*   Overly optimistic
    
*   Misses sinusoidal extremes
    

**Increasing:**

*   Safety blanket
    
*   Wider-than-needed ranges
    

**Recommended:** 3–6

MAX\_MARGIN = 30.0
------------------

**What it does:**Hard ceiling for range width.

**Lower value:**

*   Protects against runaway
    
*   Might fail under sustained large noise bursts
    

**Higher value:**

*   Safety net for chaotic spikes
    
*   Score punished severely when triggered
    

**Recommended:** 25–40

🔮 Parameter Interaction Notes (Important)
==========================================

These parameters interact:

*   K\_INITIAL, K\_MIN, K\_MAX, and K\_ADJUST\_STEP→ control the _tightness_ of predictions
    
*   OUTLIER\_FACTOR and OUTLIER\_IGNORE\_FOR→ control _robustness_ against shocks
    
*   RESID\_STD\_WINDOW and REGIME\_FACTOR→ control _reactivity_ to volatility
    
*   MAX\_WINDOW and MIN\_WINDOW→ control _trend smoothness_
    

Small changes produce large performance differences.

🧵 Tuning Strategy
==================

If your model:

*   misses too often → increase K\_INITIAL or K\_MIN
    
*   ranges are too wide → decrease TARGET\_HITRATE
    
*   fails after shocks → lower OUTLIER\_FACTOR
    
*   reacts too slowly to new trends → decrease MAX\_WINDOW
    
*   oscillates wildly → increase RESID\_STD\_WINDOW


# ⚠️ **Common Failure Modes**
| Symptom                      | Cause                      | Fix      |
| ---------------------------- | -------------------------- | -------- |
| Sudden bursts of misses      | too small `K_MIN`          | raise it |
| Overly wide ranges           | high `TARGET_HITRATE`      | lower it |
| Reacts slowly to trend flips | large `MAX_WINDOW`         | reduce   |
| Oscillating margin widths    | large `K_ADJUST_STEP`      | reduce   |
| Panic widening after spike   | large `OUTLIER_IGNORE_FOR` | reduce   |
