# Cite a measurement before converting it

Run this standalone consumer from this directory with no weights or network access.

    fpm test --profile strict
    fpm run --profile strict

The example prints the choices, uses a fixed selection of 2 and asks for the
length at bench B at 09:35 in millimetres.

    0 defer
    1 Bench A length at 09:35 measured 23.7 mm
    2 Bench B length at 09:35 measured 2.37 m
    Line 2 bytes 34-39 2.37 m = 2370.00 mm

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

The generator in test/test_evidence.f90 fixes 120 synthetic families. Keep
IDs 1 to 80 for development and 81 to 120 together for evaluation. Each
family checks an equal-valued distractor, reordered rows, changed units, a
prior observation and another attribute. It also tests conflicting and
missing evidence. The tests check both the rules and injected IDs against
known spans, including deliberately wrong IDs with the right numeric value.

These deterministic checks exercise all 120 families. They do not measure
model accuracy or generalization. [Issue #163](https://github.com/pueo-labs/fortransformer/issues/163)
tracks the remaining comparison of generated answers and ID selections
under a matched local model budget. Keep evaluation families out of prompt
tuning and report counts when baseline errors are too rare for a ratio.
