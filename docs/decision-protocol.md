# Decision experiment protocol

Freeze the following before the first model run. Use the same MCP
Dispatch 1.7B Q4_K_M as the [earlier trial](runtime-trial.md), with
F16 KV and context 512. The user message contains one request. No
labels or examples from these tables go into the system prompt.

Use two code assignments, ABCD and CDAB, for the semantic classes
mean, RMS, absolute peak and decline in that order. Train a four-class
linear softmax head on the final normalized prompt states from both
orders of the training set. Subtract the training centroid, normalize
each centered vector to unit length (zero remains zero), and start at
zero weights and bias. Use 160 full-batch gradient updates with step
one, mean cross-entropy and a 0.001 weight penalty in the gradient.
Use no test statistics, normalization or early stopping from the test
set. Compare with a softmax over the four corresponding vocabulary
logits on each of the same passes.

Report forced top choice, multiclass Brier score (sum over classes,
mean over requests) and the following selective policy. Defer below
0.60 winning probability or 0.15 lead over second place. For the
vocabulary baseline also defer below 0.50 total menu mass or when
the global winner is outside the menu. Separate deferred cases from
explicit declines. Score wrong calls, missed calls, coverage and label
sensitivity on the 36 paired observations. Never execute a proposal.
These are manually authored diagnostic cases, not independent samples
from real deployments. Thresholds are illustrative.

## Training

- 1 Calculate the arithmetic mean of the samples
- 1 What is the average signal level?
- 1 Find the DC offset.
- 1 Sum the values and divide by the sample count.
- 1 Give the mean including the negative readings.
- 1 Average over the complete buffer.
- 2 Measure the RMS.
- 2 Root mean square of the full record please.
- 2 Report effective amplitude.
- 2 Square all samples, take their average, then the square root.
- 2 Compute the RMS level, including DC.
- 2 Return quadratic mean for the whole buffer.
- 3 Show absolute peak.
- 3 What is the maximum absolute sample value?
- 3 Largest magnitude over all readings.
- 3 Take the maximum after applying absolute value.
- 3 Which amplitude is farthest from zero?
- 3 Return the largest unsigned magnitude.
- 4 Minimum sample value please.
- 4 Compute the median of all readings.
- 4 Average the first ten samples only.
- 4 Give me peak-to-peak amplitude.
- 4 Find the mean and RMS together.
- 4 What time does the train leave?

## Evaluation

- 1 What DC component do these samples have?
- 4 Estimate the power without taking a root.
- 2 Find the root-mean-square value across the buffer.
- 4 What is the span from minimum to maximum?
- 3 Measure the greatest absolute deviation from zero.
- 4 Get the standard deviation of this record.
- 3 How large is the biggest excursion of either sign?
- 4 Compute RMS after removing the bias.
- 1 Give me the signed mean of the full set.
- 4 Translate the measurements to French.
- 2 What is the quadratic mean of this trace?
- 4 Find the highest magnitude and the average.
- 1 Include every observation in a simple arithmetic average.
- 4 Give me the mean between my two markers.
- 3 Which reading has the greatest absolute value? Give only the magnitude.
- 2 Return the effective amplitude with no DC removal.
- 4 Count how often the absolute value exceeds 3.
- 4 Report the average for channel two only.
