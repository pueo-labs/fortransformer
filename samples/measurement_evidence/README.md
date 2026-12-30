# Cite a measurement before converting it

Run this standalone consumer from this directory with no weights or network access.

    fpm test --profile strict
    fpm run --profile strict

The default demo prints the choices, uses a fixed selection of 2 and asks for the
length at bench B at 09:35 in millimetres.

    0 defer
    1 Bench A length at 09:35 measured 23.7 mm
    2 Bench B length at 09:35 measured 2.37 m
    Line 2 bytes 34-39 2.37 m = 2370.00 mm

## Matched three-arm comparison

Run the weight-free rules baseline, the offline synthetic-fixture plumbing check,
or a live local GGUF model comparison over the frozen 120-family benchmark
(`dev` = families 1 to 80, `eval` = held-out families 81 to 120, `all` = 1 to 120):

    fpm run --profile strict -- --benchmark --split eval
    fpm run --profile strict -- --benchmark --split eval --limit 4 --fixture-model
    fpm run --profile release -- --benchmark --split eval --model /path/to/model.gguf

Each family pairs five answerable notes (equal-valued distractor on another bench,
reordered rows, changed source unit, superseded earlier timestamp, different
attribute distractor) with two unanswerable notes (conflicting current readings
and missing observation), split evenly across length (`m`, `cm`, `mm`) and
absolute temperature (`C`, `F`, `K`).

The comparison evaluates three arms on matched prompts, weights, and budgets:

1. `rules_only`: calls `measure` directly with no model weights.
2. `direct_schema`: runs `ft_generate_schema_constrained` with a compiled JSON
   schema for `status`, `line`, `value`, and `unit`. Wrong source spans count as
   wrong measurements even when the numeric digits coincide.
3. `id_pointer`: runs `ft_generate_choices_constrained` over closed candidate IDs
   (`0` to `N`) and passes only the chosen integer ID into `measure`. Fortran
   verifies the span against the original note and performs every conversion.

`--fixture-model` generates temporary untrained Qwen2 weights and deletes them on
exit. **It checks end-to-end schema, choice, and fail-closed safety plumbing; it
does not measure trained model accuracy.**

A reduction compares accepted wrong answers per 100 supported notes.
Both model methods must answer at least 90% of supported notes overall,
with the same population and the same number answered in each family.
This matches counts within a family. The two methods can still answer
different individual notes. The runner records counts by family ID in
`family_answers`, using -1 for an untested family. Callers supplying
only aggregate statistics can check only aggregate coverage.

Read `reduction_ratio` only when `ratio_valid` is true. Unmatched or low
coverage, fewer than five direct errors, or zero pointer errors leave
the ratio unavailable and `meets_10x` false. The report gives the counts
and the reason even when the rules-only method is preferred. The 10x
target concerns error rates, independent of execution time.

## Evidence contract

Keep one immutable note in memory for both calls. Each input line must fit
in its character buffer before the caller assigns it. Use the exact ASCII
grammar above, single spaces, one uppercase bench letter and a 24-hour
HH:MM time on the same day. Trailing space padding is ignored. Supply 1 to
32 rows with at most 96 non-padding bytes each. The accepted quantities are
nonnegative length (mm, cm, m) and absolute temperature (C, F, K) at or
above absolute zero. Use up to 15 digits with an optional leading minus and
an optional decimal point between digits. Differences, exponents, missing
units and prose are unsupported. One malformed row rejects the whole note
because it might hide a competing observation.

1. Call `enumerate` to recover candidate IDs (one-based line numbers within
   this note), original decimal text and units. The inclusive byte range
   starts at the number and ends at the unit, relative to its line.
2. Call `measure` with the original note, bench, attribute, time and requested
   unit. Omit the final argument for the rules-only picker. A selector can
   instead pass an integer ID or zero to defer. Never reuse IDs across notes.
3. The reader reparses every row and requires exactly one matching
   observation, even when two readings agree. It checks any supplied ID
   against that match, then calls the public unit converter. If
   `allocated(result%value)` is false, no citation or value is available.
   Converted values use real64. Preserve the original decimal for display.

## Test boundary

`test/test_evidence.f90` keeps the weight-free parser and conversion checks across
31 malformed lines and 120 synthetic families. `test/test_compare.f90` verifies all
120 frozen length and temperature families (840 notes), planted negative controls
(fabricated digits, rounding drift, coinciding values on the wrong source span,
out-of-range and dangling IDs, unit mismatches, duplicate identical readings,
malformed sibling rows, and false accepts on conflict/missing notes), Wilson 95%
intervals, the issue #163 decision gate (90% coverage gate, counts-only fallback
when baseline errors are below 5, rules-only preference, and 10x reduction), and
end-to-end three-arm execution on a temporary synthetic fixture GGUF.

These offline checks do not measure trained local model accuracy or generalization.
[Issue #163](https://github.com/pueo-labs/fortransformer/issues/163) tracks the
remaining live comparison on trained local GGUF weights over held-out families 81
to 120. Keep evaluation families out of prompt tuning and report counts only when
baseline errors are too rare for a ratio.
