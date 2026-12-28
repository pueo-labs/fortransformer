# Output a program can read

`--schema` makes a model fill in the fields you name, in your order and with
your types. The result is either JSON or a Fortran namelist, so a Fortran
program can load it with one `read` statement.

```json
{
  "title": "checkout",
  "type": "object",
  "properties": {
    "action": {"type": "string", "enum": ["stop", "continue"]},
    "steps": {"type": "integer", "minimum": 1, "maximum": 500},
    "note": {"type": "string", "maxLength": 40}
  }
}
```

```sh
fortransformer ask --schema checkout.json model.gguf "The residual grew for 20 steps. What next?"
fortransformer ask --schema checkout.json --namelist model.gguf "The residual grew for 20 steps. What next?"
```

```text
{"action": "stop", "steps": 20, "note": "The residual is growing."}
&checkout action = 'stop', steps = 20, note = 'The residual is growing.' /
```

```fortran
character(len=8) :: action
character(len=40) :: note
integer :: steps
namelist /checkout/ action, steps, note
read (unit, nml=checkout)
```

The values above show the format. They are not a recorded model answer.

**The schema fixes the form, not the facts.** A valid object can still hold a
wrong value. Check the values as you would check any other input.

## Supported schema

| Type | Keywords | Notes |
|---|---|---|
| `object` | `properties`, `required`, `additionalProperties` | Every property is always written, in the order given. Up to 64 in one object, nested 8 deep. A schema with too many values is refused, counting each list at its full length. Flat lists and objects have room for 1,000 values, nested lists for fewer. |
| `string` | `minLength`, `maxLength` or `enum` | The default limit is 256 characters. |
| `integer` | `minimum`, `maximum` or `enum` | Up to 18 digits. A namelist without bounds stays within a default 32-bit integer. |
| `number` | none | Up to 17 digits and a two-digit exponent, so a `real64` can hold it. |
| `boolean` | none | `true` and `false`, or `.true.` and `.false.` |
| `array` | `items`, `maxItems`, `minItems` | One type for all items, objects included. `maxItems` is required, up to 256. No arrays of arrays. |

`title` and `description` are allowed everywhere, and `$schema` at the top.
**Any other keyword is refused by name.** Ignoring one would promise a rule that
is not enforced. An enum may hold up to 64 values without backslash escapes.

In a namelist, `title` names the group, which is `result` without one. A field cannot
share the name of the group. A nested
field is written as `grid%nx`, so the matching variable is a derived type.
String limits count bytes, because that is what a character variable holds.
Property names must be Fortran names that differ by more than case.

Strings are written as plain UTF-8. The JSON form uses the short escapes such as
`\n` but not `\u`.

## Lists

A list ends when the model ends it, between `minItems` and `maxItems`.

```json
{
  "title": "review",
  "type": "object",
  "properties": {
    "readings": {"type": "array", "maxItems": 6, "items": {"type": "number"}},
    "findings": {"type": "array", "maxItems": 3, "items": {
      "type": "object",
      "properties": {
        "line": {"type": "integer", "minimum": 1, "maximum": 999},
        "problem": {"type": "string", "maxLength": 50}
      }
    }}
  }
}
```

```text
{"readings": [20.5, 21.0], "findings": [{"line": 12, "problem": "File not closed"}]}
&review readings(1) = 20.5, readings(2) = 21.0, readings_count = 2, findings(1)%line = 12, findings(1)%problem = 'File not closed', findings_count = 1 /
```

A namelist sets each element by its index and then the length, so the program
declares one more integer for each list:

```fortran
type :: finding_t
  integer :: line
  character(len=50) :: problem
end type finding_t
type(finding_t) :: findings(3)
real(real64) :: readings(6)
integer :: readings_count, findings_count
namelist /review/ readings, readings_count, findings, findings_count
```

- Declare each array with at least `maxItems` elements and a lower bound of 1.
  Elements past the length keep their old values.
- No other field may have the name of a length.
- Items may repeat. `uniqueItems` is refused, like every other array keyword.
- **Prefer JSON for lists with a small model.** In one trial, Llama-3.2-1B
  filled the JSON form of a similar schema with every reading and finding. In
  the namelist form it left both lists empty. That is one prompt, not a measurement.

## When the token limit is too small

If the limit arrives before the last field, the command prints the partial text
to standard error and exits with status 1. With `ask` or `run --plain`, standard
output stays empty.
`--json-object` and `--namelist` alone now do the same. In the library, the status
is `FT_ERR_LIMIT` and the partial text is still returned.

## Which option to use

| Option | What is checked |
|---|---|
| `--choices A,B` | The answer is one of the listed texts, scored as a whole. |
| `--schema FILE` | Fields, order, types, ranges and lengths. |
| `--json-object` | Any one complete JSON object (RFC 8259), up to 16 levels deep and with at most 40 blanks in a row. |
| `--namelist` alone | Quotes, group name and characters. It can still fail a `read`. |

## From a program

```fortran
type(ft_schema_t) :: schema

call ft_schema_compile(text, schema, status, namelist=.true.)
call ft_generate_schema_constrained(model, kv, ws, prompt_ids, 200, sampler, rng, &
                                    schema, ids, output, status, use_par=.true.)
```

A compiled schema is read only and can serve many requests. The workspace `ws`
caches the vocabulary's decoded token byte table after the first masked call, so
repeated requests with the same workspace and model skip rebuilding it. Pass
`start_pos0` with the uncached prompt suffix to reuse a prefix already in `kv`
across `ft_generate_choices_constrained`, `ft_generate_json_constrained`,
`ft_generate_namelist_constrained` and `ft_generate_schema_constrained`. The
CLI's `run --load-kv` and `run --kv-dir` use the same prefix reuse and report
`cached_tokens` in `--json` output.

## Does it help?

For form, yes with a very small model. For facts, no clear gain here.

[This program](../example/measure_schema.f90) builds 48 short maintenance notes
with known answers and asks for four fields. Each mode gets the same prompt and
always takes the most likely token.

| Model (Q4_K_M) | Mode | Plain JSON object | Pump | State | Hours | Leak | Usable and all right | Tokens per note | ms per token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | free text | 0 | 28 | 40 | 48 | 48 | 0 | 42.6 | 67.1 |
| Qwen3-0.6B | `--json-object` | 48 | 28 | 39 | 48 | 48 | 23 | 37.6 | 71.3 |
| Qwen3-0.6B | `--schema` | 48 | 36 | 36 | 48 | 48 | 26 | 32.8 | 66.3 |
| Qwen3-1.7B | free text | 48 | 24 | 38 | 48 | 48 | 22 | 33.8 | 123.8 |
| Qwen3-1.7B | `--json-object` | 48 | 24 | 38 | 48 | 48 | 22 | 32.8 | 128.3 |
| Qwen3-1.7B | `--schema` | 48 | 24 | 38 | 48 | 48 | 22 | 32.8 | 124.0 |

- The 0.6B model wrapped every free answer in a Markdown code fence, so none
  parsed as it stood. A program could strip the fence. The three modes hold
  similar facts.
- The 1.7B model already wrote plain objects, so the schema changed no score.
- Both models often named the wrong pump when the note mentioned two. **About half
  of the well-formed answers held at least one wrong value.**
- A schema added no time per token that this run could show. `--json-object`
  added about 4 ms, because most of the vocabulary is valid inside a free string.
- In the Wave 52 measurement below, each request rebuilt its table of token bytes
  (about 78 ms in the reported time to first token). The workspace now caches
  that table after the first masked request for a model.

One prompt, one task, two models and generated notes. Times are from one run on
shared four-core hosted runners with Flang, and the two models ran on different
processors, so compare times only within a model.

## How it is checked

One token can end a string and begin the next field, so the rules work on bytes
and not on tokens. [The test](../test/test_schema.f90) does the following:

- It lists every valid output of small schemas with separate code. The checker
  must allow exactly the right next bytes after every prefix. Integer ranges and
  enums are tried with all 256 bytes. Strings use an alphabet of about 30 bytes
  that covers every escape, quotes and characters of one to four bytes.
- It does the same for lists of numbers, words, objects and objects that hold
  lists, alone and next to other fields.
- It reads 500 random namelists with lists into arrays. The text rebuilt from
  those arrays must be the text that was read.
- It checks the byte rules for UTF-8 against all 1,112,064 characters.
- It compares the JSON grammar with a separate parser on about 1.6 million short texts.
- It reads 1,000 random namelist outputs with the compiler's own `read` and compares the values.
- It generates from a synthetic model whose vocabulary holds single bytes, joined
  tokens and control tokens.
