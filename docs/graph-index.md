# What the source graph can answer

Find a procedure's defining module and the first line of its declaration.

```sh
fpm run -- graph --hops 1 --query ft_model_load src/engine/ft_model.f90
```

The first edge should link `ft_model` to `ft_model_load` through
`defines_subroutine`. An exact connected name takes precedence over shorter
substring matches, so `ft_model`'s dependencies no longer come first.
A partial query such as `model_loa` still works. The grounded whole-identifier
search in [agent sessions](agent-sessions.md) keeps its existing semantics.

## Distinguish a declaration from a definition

```sh
fpm run -- graph --hops 1 --query ft_progress_iface src/engine/ft_agent.f90
```

The `ft_agent` module **declares** its progress callback inside an abstract
interface. The first edge points at the callback header. Ordinary and named
interface blocks also produce `declares` edges for explicit subroutine and
function headers. A generic list such as `module procedure work` inside an
interface produces no edge. The reader does not resolve generic dispatch.

A submodule uses the ID `ancestor:child`. Its `extends` edge points to its
immediate parent. For example, `submodule (root:child) leaf` connects
`root:leaf` to `root:child`. A separate `module procedure reset` body there
adds `root:leaf --implements--> reset`. A full procedure header outside
an interface still produces a definition. Querying `reset` can show both
the prototype and body when both files are indexed. These are syntactic
relationships. Check the file and line on each edge before inferring that
same-named procedures belong together.

## Trace a named import

To find the module supplying a local name, use the importing module or
program followed by two colons and the local spelling.

```sh
fpm run -- graph --imports --hops 1 --query ft_agent::ft_json_extract_string src/engine/ft_agent.f90
```

The first edge is from `ft_agent::ft_json_extract_string` to
`ft_eval::ft_json_extract_string`, with the first line of the USE statement
as evidence. With `use io, only: read => fetch` inside module `demo`, query
`demo::read` to see `io::fetch`. In the library, pass `imports=.true.` to
`ft_kg_index_fortran_file`.

Only the leading block of USE statements in a named module or program
contributes these edges. The reader handles continued lists, plain names
and name-to-name renames in ONLY lists. It skips explicit intrinsic modules,
operators, assignments, wildcard imports and procedure-local imports.
It does not resolve re-exports, host association or calls. Qualified symbols
consume additional nodes. Index fewer files if the reader returns a limit
error. Default indexing and pi keep the existing graph.

The four supply questions below were replayed on the source at `93f9132`.
Qualified queries found the expected first edge at ft_agent.f90 lines 24
and 19 and ft_pi.f90 lines 10 and 23. These are four targeted checks. The
historical table uses the original queries and remains unchanged.

## Trace scoped calls

To trace which procedures call a subroutine (including `if (...) call ...`,
continued statements, procedure-local and module-level `USE, ONLY:` renames,
nested `contains` procedures, and forward same-module calls), pass `--calls`:

```sh
fpm run -- graph --imports --calls --hops 1 --query ft_kv_cache::ft_kv_cache_reset src/engine/ft_agent.f90
```

The graph records resolved calls as `caller_owner::caller --calls--> target_owner::callee`
with the first physical line of the `call` statement. Type-bound calls
(`call obj%method(...)`) and calls to unqualified or external names are kept
explicitly as `calls_unresolved` targeting `unresolved::<name>`. In the library,
pass `calls=.true.` to `ft_kg_index_fortran_file`. Default indexing and `pi`
keep the existing graph unchanged.

Call resolution tracks up to 512 distinct local USE ONLY names per program
unit and 128 per procedure. Names are case insensitive. A repeated name
updates its target even when the table is full. Another distinct name
returns `FT_ERR_LIMIT` and stops indexing before pending calls are emitted.
Discard the partial graph on failure. Interface declarations, default
indexing and `--imports` alone do not consume these slots.

Measured offline with `example/measure_graph.f90 --imports --calls` (GCC 16.2,
reference profile):

| Repository (`src/` + `app/`) | Files | Statements | Nodes | Edges | Imports | Resolved `calls` | `calls_unresolved` | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pueo-labs/fortransformer` | 58 | 40,357 | 4,367 | 5,490 | 1,925 | 1,934 (96.5%) | 70 | 0.39 s |
| `pueo-labs/swirltran` | 79 | 77,793 | 6,277 | 7,955 | 2,929 | 2,724 (93.2%) | 200 | 0.64 s |

## Reader contract

The free-form reader joins lines ending in `&`, skips intervening blank and
comment lines, accepts a leading `&` and handles split tokens. It masks quoted
text, including doubled delimiters, before interpreting comments and semicolons.
It cites each statement's first physical line. See the
[free source form rules](https://www.intel.com/content/www/us/en/docs/fortran-compiler/developer-guide-reference/2026-2/free-source-form.html).
The reader does no preprocessing, include expansion or scope resolution.
Module names, types and procedures share a case-insensitive name table.
An edge alone cannot disambiguate two helpers of the same name.

Source and TSV readers return `FT_ERR_LIMIT` above 10,000 characters per record,
8,192 distinct nodes or 32,768 distinct edges. A repeated edge still fits a full
table. The source reader also limits a normalized statement to 65,536 characters.
An unfinished continuation, character literal or interface block returns
`FT_ERR_FORMAT`.
Check status before using results. A failed library call may have added earlier
entries. Discard that candidate as the session loader does. The optional
`integer(int64)` output `statement_count` on `ft_kg_index_fortran_file` counts
nonempty statements, including those without graph edges.

## Twenty source questions

This is a hand-picked diagnostic for [#159](https://github.com/pueo-labs/fortransformer/issues/159).
It covers the agent, team, MCP, session, model and cache paths. The inputs
are [the engine files at 0132676](https://github.com/pueo-labs/fortransformer/tree/0132676/src/engine).
For each definition, query the named procedure. For each module dependency,
query the imported module. Use `graph --hops 1 --query NAME FILE` on the
single file in the answer column. Score the first edge only, including its
line. An absent edge type cannot answer its question, even if the right
identifier appears elsewhere in the results.

| Question | Expected file and line | Before | Now |
| --- | --- | --- | --- |
| Where is `ft_agent_run` defined? | ft_agent.f90:1123 | Miss | Hit |
| Where is `ft_team_run` defined? | ft_team.f90:154 | Miss | Hit |
| Where is `ft_mcp_handle_line` defined? | ft_mcp.f90:120 | Miss | Hit |
| Where is `ft_model_load` defined? | ft_model.f90:199 | Miss | Hit |
| Where is `ft_pi_repl` defined? | ft_pi.f90:172 | Miss | Hit |
| Where is `ft_pi_attach` defined? | ft_session_store.f90:70 | Hit | Hit |
| Where is `ft_kv_cache_reset` defined? | ft_kv_cache.f90:334 | Miss | Hit |
| Where is `ft_kg_build_csr` defined? | ft_graph.f90:153 | Hit | Hit |
| Does `ft_pi` use `ft_graph`? | ft_pi.f90:23 | Hit | Hit |
| Does `ft_session_store` use `ft_retrieval`? | ft_session_store.f90:8 | Hit | Hit |
| Which module supplies `ft_json_extract_string` to the agent? | ft_agent.f90:24, ft_eval | Missing | Missing |
| Which module supplies `ft_kv_cache_reset` to the agent? | ft_agent.f90:19, ft_kv_cache | Missing | Missing |
| Which module supplies `ft_pi_attach` to pi? | ft_pi.f90:10, ft_session_store | Missing | Missing |
| Which module supplies `ft_kg_query_context` to pi? | ft_pi.f90:23, ft_graph | Missing | Missing |
| Which module supplies `ft_team_run` to MCP? | ft_mcp.f90:24, ft_team | Missing | Missing |
| Where does `ft_agent_run` first reset the cache? | ft_agent.f90:1176 | Missing | Missing |
| Where does `ft_pi_attach` call the graph reader? | ft_session_store.f90:123 | Missing | Missing |
| Where does `ft_pi_repl` initialize the tree? | ft_pi.f90:206 | Missing | Missing |
| Where does `ft_pi_repl` launch the team? | ft_pi.f90:507 | Missing | Missing |
| Where does `ft_mcp_handle_line` run the agent? | ft_mcp.f90:471 | Missing | Missing |

The CLI supplied the requested first edge for 4 of 20 questions before and
10 of 20 now. Six improvements came from exact name selection. Ten questions
still require symbol imports or calls. This measures graph retrieval on known
files. It does not measure natural-language answers, BM25, or live `[G1]`
citation quality. The sample deliberately includes questions about missing
relationships and cannot estimate how often users ask them.

## Statement count comparison

Run the example on the pinned inputs, in order. Each row reports the input
ordinal, statement count for that file, cumulative nodes and edges, then CPU
seconds for that file. No weights, network or external parser are needed.

```sh
fpm run --example measure_graph --profile strict -- src/engine/ft_agent.f90 src/engine/ft_model.f90
```

For a separate development check, load each file in fortls 3.2.2 with
`FortranFile.set_contents(lines, detect_format=False)` and `fixed=False`.
Skip blank and comment lines. At each remaining line use
`get_code_line(i, backward=False)`, concatenate the current and following
pieces and advance by one plus the number of following pieces. Apply
`strip_strings(..., maintain_len=True)`, drop text after the first `!`,
split at `;` and count nonblank pieces. See the
[fortls parser](https://github.com/fortran-lang/fortls/blob/a94898dd852f06aa2eb72ff34e00caad3142efd0/fortls/parsers/internal/parser.py).
The second sample uses the first five sorted files under
[swirltran src/core at a997775](https://github.com/pueo-labs/swirltran/tree/a997775/src/core).

| Source | fortls | measure_graph |
| --- | ---: | ---: |
| ft_agent.f90 | 1241 | 1241 |
| ft_model.f90 | 1417 | 1417 |
| ft_pi.f90 | 585 | 585 |
| ft_session_store.f90 | 377 | 377 |
| ft_graph.f90 | 422 | 422 |
| swirltran_3d.f90 | 2187 | 2187 |
| swirltran_advect.f90 | 330 | 330 |
| swirltran_analysis.f90 | 2262 | 2262 |
| swirltran_bench.f90 | 2704 | 2704 |
| swirltran_buoy.f90 | 426 | 426 |

All ten file counts matched, totaling 11,951 statements. Equal totals alone
cannot establish matching boundaries or correct edges. The offline fixtures in
`test/test_phase_e.f90` check target names, line numbers and failure paths.

A separate run over all 147 tracked `.f90` and `.F90` files at swirltran
`a997775`, in Git tree order, counted 77,205 statements, 1,714 nodes and
2,346 edges. This includes examples, tests and documentation checks, with
preprocessor lines read as text. On Windows x64 with a Ryzen 9 5950X and
GFortran 16.2 strict profile, one warm run took 0.99 seconds wall time
including startup. The largest sampled process peak working set was 6.73 MiB
(5 ms polling). The example builds the index only, without CSR traversal.
These figures describe one machine and the edge types before interface and
submodule indexing.

As a feasibility check, [GCC call graph output](https://gcc.gnu.org/onlinedocs/gcc/Developer-Options.html)
from `-O0 -fcallgraph-info -c` on `ft_agent`, `ft_pi` and `ft_session_store`
identified direct calls to `ft_kv_cache_reset`, `ft_tree_init` and
`ft_kg_index_fortran_file` with their source lines. Before serving new
relationships to pi, compare scoped call and import edges on both projects
against independent references. The proposed gate is at least 95 percent
precision and recall for each edge type. That comparison is still open.
