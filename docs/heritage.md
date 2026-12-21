# Heritage

fortransformer is written in Fortran because of what Fortran was at its best: a language in which a scientist could write the equations, trust the compiler with the speed, and share small numerical kernels that other people could rely on. This page records that history with sources and says what each part of it means for the code. It is not a claim that the project reproduces that era. It is a set of habits borrowed on purpose.

## Why this project uses Fortran

```
> be FORTRAN
> 1957
> doing your matmuls in DO loops
> 69 years later
> still doing your matmuls
> now they call it "attention"
> mfw it is the same loop
```

In 1954 John Backus's group at IBM set out to let a scientist write a numerical procedure in "a concise language like that of mathematics" and still get a program as fast as one coded by hand. Within a generation Fortran's numerical community had its own habits: small kernels with a stated contract, shared openly (BLAS, LAPACK, Netlib).

That is the spirit this project borrows. Each kernel reads like its equation and agrees with a reference. The compiler gets to be clever so the source does not have to be. A run ends with a plain printed receipt, including cryptographic digests and parity status. The program stays small, standard, and free of dependencies, so one person can read it end to end, and so it still builds in twenty years.

The rest of this page gives the history, with sources and its limits. Where pure-Fortran inference genuinely fits real scientific/HPC projects (and where it does not) is in [use-cases-and-future.md](use-cases-and-future.md).

## What Fortran was at its finest

This is a short, sourced account. It is deliberately about the first years and the library era, not about every dialect that followed.

**Mathematics that reads like the formula.** The 1954 goal was to let a programmer state a numerical procedure "using a concise language like that of mathematics" and still get an efficient program (Backus et al. 1957, p. 188). The 1957 paper's first example is the quadratic root as a single statement, and it points out that the translator computes `(B/2.0)` once and squares it by multiplication (p. 189).

**A compiler that did the clever part.** Backus wrote that the group "always regarded the real problem to be that of consistently producing object programs about as efficient as hand coded ones, because we figured that if we didn't do that, no one would use the system" (Backus 1981, presentation). The compiler had six sections. Robert Nelson and Irving Ziller built the one that analysed loops and array subscripts. Peter Sheridan optimised arithmetic expressions. Lois Haibt planned and programmed the section that split programs into basic blocks and estimated, by a Monte Carlo simulation, how often each would run. Sheldon Best wrote the register allocation that used those estimates (Backus 1981, pp. 33-35). The authors were "astonished" at transformations they "would not have thought to make as programmers ourselves" (p. 35).

**A scientist who owned the whole program.** Part of the aim was "a language which would make it possible for engineers and scientists to write programs themselves" (Backus 1981, p. 29). The 1957 paper gives one self-selected case: a programmer took a one-day course, wrote a 47-statement job in four hours, found his one error by reading the output, and estimated that hand coding would have taken about three days plus debugging (Backus et al. 1957, p. 188).

**Numbers and programs that travelled.** FORTRAN 66 was the first programming language standardised nationally and then internationally (Seven Ages). In 1962 Cleve Moler wrote a Fortran program for simultaneous equations whose card decks were passed around widely, including through the SHARE user group (Moler). EISPACK began as a translation of Algol procedures from the Wilkinson-Reinsch handbook into Fortran; its manual appeared in 1976 and LINPACK's in 1979 (Moler).

**Small, sharp, shared tools.** The BLAS drew a line between machine-tuned building blocks and the linear algebra written on top of them (BLAS). They were specified as Fortran subprograms in three levels, in 1979, 1988 and 1990. Netlib began in 1985 so that a researcher could fetch one routine instead of a tape-sized package, and it still hosts EISPACK, LINPACK, FFTPACK and LAPACK (Netlib). Moler wrote the first MATLAB so that students could use EISPACK and LINPACK without writing Fortran (Moler).

**The joy of a run that works.** On 20 April 1957 an unlabelled copy of the compiler deck reached the Westinghouse Bettis installation. Working largely by guesswork, the people there got it to compile a test program, got a diagnostic naming a missing comma in a particular statement, and then received 28 pages of correct results (Backus 1981, pp. 38-39). The 1957 paper ends by calling "the intellectual satisfaction of having formulated and solved some difficult problems of translation" almost a sufficient reward for the work. Lois Haibt, looking back in 2001, described the flow-analysis work as challenging rather than drudge work, and the project as exciting because it was new to the world (Haibt 2001).

**A promise that was measured.** The efficiency claim was made in 1954 "on the basis more of faith than of knowledge" (Backus 1981, p. 29). The 1957 paper then reported that the compiler does not normally produce programs appreciably longer than the corresponding hand-coded ones (Backus et al. 1957, p. 197), and the group recorded its own misses: a completion estimate of about six months that ran to April 1957, and early optimism that debugging would nearly disappear (Backus 1981, pp. 30-32).

The people on the 1957 paper were Backus, Beeber, Best, Goldberg, Haibt, Herrick, Nelson, Sayre, Sheridan, Stern, Ziller, Hughes and Nutt. Grace Mitchell joined in spring 1957 and wrote the Programmer's Primer (Backus 1981, p. 40).

## From value to practice

The entries below describe the practices adopted across Waves 1 through 17 (see [ROADMAP.md](../ROADMAP.md) for the status of each wave).

| Value from the history | What it means in this project |
|---|---|
| Source that reads like the formula | Each kernel's header states the equation and the reference function it must agree with. Names follow the symbols in the equations. The reference forward pass uses plain, explicit Fortran loops with parenthesized order and fixed accumulation types ([docs/math.md](math.md)), never compiler-supplied or library-backed `matmul`/`dot_product`/`sum` intrinsics. Blocked or intrinsic-backed variants are measured as separate labeled rows and kept only if they win on the published terms (ROADMAP wave 8). |
| Trust the compiler | The plain hand-written loop version is the baseline. Compiler intrinsics (`matmul`, `dot_product`, `sum`) are measured as separate labeled rows and never the default. A hand-tuned kernel is kept only if it beats the baseline by a margin stated in advance, on every supported compiler, with parity unchanged (ROADMAP wave 8). The project does not link an external BLAS. |
| A person owns the whole program | The engine is one fpm library with a thin command line on top and no dependencies, so a reader can follow one token from the model file to the printed text. |
| Tested numerical kernels | Each kernel lives in a small module with one stated contract and its own test against the reference. The parity ladder is how contracts are checked. |
| Portable, reproducible numbers | The reproducibility contract (wave 12) names its scope: model file, compiler and instruction set. Every flag that changes rounding is recorded. The project's own random number generator (`src/core/ft_rng.f90`, wave 11) exists for the same reason: the standard's `random_number` differs across compilers. |
| Programs that outlive their machines | GGUF files are read with standard stream I/O. Test files are pinned by hash and the reference llama.cpp commit is pinned in the repository. No dependencies, no C. |
| A run that ends in a printed result | Every run ends with a plain-text summary that includes the parity status, in the spirit of a line-printer listing. A sketch follows. |
| Built to last decades | Standard Fortran 2018 only, a checked language rule (issue #10), and fixtures that do not depend on any network service. |

## A run summary, sketched

This is the original design sketch with placeholder values; the live run summary implemented in `app/main.f90` prints the same plain-text receipt at the end of every run.

```
FORTRANSFORMER RUN SUMMARY
  model          <file>    sha256 <hash>
  architecture   <arch>    layers NN    heads NN    context NNNN
  compiler       gfortran X.Y    flags <as built>
  threads        N
  reference      llama.cpp <pinned commit>
  tokens         prompt NNN    generated NNN
  parity         PASS | FAIL | NOT CHECKED    (ladder step N)
  speed          prompt N.N tok/s    generation N.N tok/s
```


## Later practice that fits the same values

The history above is from the first years and the library era. Later Fortran practice added habits that still serve those values. This section records the ones this project is taking, including where the advice disagrees, and what the language rule buys and costs. A first look may come from novelty; a tool is kept because it is polished and because its numbers can be checked.

### Where the advice disagrees

| Question | The disagreement | What this project does |
|---|---|---|
| Whole-array syntax or explicit loops? | Whole-array form states the result in one go; many performance engineers trust simple loops more, and intrinsics such as `matmul`, `dot_product` and `sum` leave summation order and library dispatch up to the compiler. Backus's 1977 lecture argued against word-at-a-time thinking (Backus 1978), which is our reason for keeping array expressions where order is unambiguous, not a claim he endorsed this project. | The plain hand-written sequential loop with parenthesized order is the reference path and the teaching text ([docs/math.md](math.md)), because it pins accumulation order and avoids hidden library calls. Compiler intrinsics (`matmul`, `dot_product`, `sum`) and blocked paths are measured as separate labeled rows and kept only if they win on the published terms (ROADMAP wave 8). |
| Derived types in hot code? | Abstract types help at the edges; indirection in inner loops is a risk. | Derived types may be used at the outer level (file headers, model metadata). Kernels use plain arrays and plain loops. If dispatch is used, its cost is measured and must be negligible. |
| Coarrays or not? | Under the language rule, coarrays are the only standard way to split a run across images. Their value is not assumed. | A coarray run is always compared with a single-image `do concurrent` run on the same problem. Multi-node runs that need an extra library are a non-goal. |
| Bit-for-bit or tolerance? | Some work demands bit-identical results; some accepts a stated tolerance. | Both, clearly labeled: a reproducible mode with a fixed reduction order (the default for parity), and a labeled fast mode with documented tolerances. No speed number is published without its parity status and its mode. |
| Directives? | Vendor or OpenMP directives are everyday tools in some shops. | The default build has none. A compile-only flag that only parallelizes `do concurrent` may appear on a labeled benchmark row, never on the default build. |

### What we will keep and measure

These practices guide the implementation across the roadmap. None of them changes the language rule.

1. **Per-kernel, per-compiler numbers against the machine.** End-to-end times sit beside tokens per second as a fraction of measured memory bandwidth, for each kernel and each compiler.
2. **Tests with known answers and stored reference data.** `fpm test` on a clean checkout needs no other program. Checked-in tokenizations, per-layer checksums and top-k logits are the fixtures. llama.cpp is a development-time source of those files, never a test or run dependency.
3. **A written reproducibility contract.** It states which results are bit-identical across runs, thread counts and compilers, and which are not (ROADMAP wave 12). Stored checksums in CI enforce what is claimed. The cost of fixed reduction order is measured and published.
4. **A compiler matrix with the strict standard.** gfortran is first; Flang and others follow as they allow. Builds used for published parity numbers use strict standard flags and do not use `-ffast-math`.
5. **Named precision and rounding.** Real kinds are named. Error bounds on the key reductions are recorded, and near-tie greedy steps are logged.
6. **A readable reference path kept for good.** A slow, obviously correct forward pass is kept as the test oracle for every later optimized path, and as the text a new reader starts with.
7. **A small kernel layer.** Each kernel lives in a small module with one stated contract and its own test. The rest of the engine is written in terms of them.
8. **Honest scaling.** For `do concurrent` and coarrays, report both a fixed-size (strong) and a growing-size (weak) series, with a single-thread or single-image baseline in absolute time, and with spread. Speedup is never published without that baseline (Hoefler and Belli, SC 2015).
9. **A short users' guide.** A plain document that states what the program computes, how it was tested, and its limits. It sits under the README, not in place of it.
10. **Composability.** The engine is an fpm library; the command line is a thin client of it.
11. **GPU offload only by compile-only flags.** `do concurrent` is offloaded by compiler flags (ROADMAP wave 10); the language rule is not relaxed to reach a GPU, so no directives, CUDA Fortran or C.

### What the language rule buys and costs

The rule (standard Fortran 2018, no C, no OpenMP in the source, no libraries, optional extras in one module off by default) is a portability and honesty constraint, not an aesthetic.

It buys a clean comparison of compiled Fortran with a carefully written competitor, a program that other people can build with `fpm` and a compiler and nothing else, and a single source text that does not depend on a vendor directive set or on llama.cpp at build or test time.

It costs vendor directives, OpenMP in the source, MPI, C interop in the default build, memory-mapped loading, and any Fortran library including stdlib or an external BLAS. Those are accepted costs.

## Honest limits

- **Same code, same answers is a claim about a setup, not about the language.** The Fortran standard lets a processor "evaluate any mathematically equivalent expression, provided that the integrity of parentheses is not violated", and states that "mathematically equivalent expressions of numeric type can produce different computational results" (Fortran 2018 draft, 10.1.5.2.4). It also notes that parentheses can be used to control "the magnitude and accuracy of intermediate values". gfortran honours parentheses by default unless `-Ofast` is given (GNU Fortran manual), and fused multiply-add contraction is controlled by `-ffp-contract` (GCC manual). So any bit-for-bit claim here names a compiler, a version, the flags that affect rounding, and a CPU.
- **Parallel loops give up an order.** `do concurrent` iterations may execute in any order, so a reduction's summation order is a decision the project has to make and record, not something the language gives for free.
- **What lasts is often the algorithm and the interface, not the source.** SciPy has now replaced all of its Fortran 77 with other implementations, and contributors on that tracking issue name arithmetic IFs and computed GOTOs as the hard part of reading it (SciPy issue 18566). Modern Fortran dropped the arithmetic IF (Fortran 2018 draft, introduction). Writing in the modern subset is part of building for the long term.
- **Backus's own verdict was mixed.** In his 1977 lecture he argued that conventional languages, "Fortran and Algol 68" alike, keep us thinking one word at a time, and added that "some might say that I bear some responsibility" (Backus 1978, section 4). In the 1981 paper he wrote that it was "perhaps natural and inevitable" that languages like Fortran developed out of the von Neumann computer as they did, and he regretted that the FORTRAN IV compiler tried to be both fast and optimising (Backus 1981, pp. 41-42). Whole-array statements and `do concurrent` let a program state the shape of a result rather than walk it. That is our reading of where modern Fortran went, not something Backus said.
- **Weather history is easy to overstate.** The first computer forecasts, on ENIAC in 1950, were programmed "at the level of machine code; high-level languages such as FORTRAN were still in the future" (Lynch 2008). Fortran first reached IBM 704 sites in April 1957 (Backus 1981, p. 39). Fortran is a large part of modern weather and climate modelling, for example the Weather Research and Forecasting model, which its users' guide says is "primarily written in standard Fortran 90 (with some 2003 capabilities)" (WRF), but the 1950s forecasts were not Fortran.

## Style notes

Output is plain text that fits in 80 columns, so a run summary pastes cleanly into an issue or a log. Retro touches stay in the summary format and the naming and never get in the way of the numbers.

## Sources

Accessed 6 December 2026. Page numbers for Backus (1981) are those of the Academic Press printing.

- **Backus 1981.** John Backus, "The History of FORTRAN I, II, and III", in R. L. Wexelblat (ed.), *History of Programming Languages*, Academic Press / ACM, 1981, pp. 25-45 (first published in ACM SIGPLAN Notices 13(8), August 1978). <https://softwarepreservation.computerhistory.org/FORTRAN/paper/p25-backus.pdf>
- **Backus 1981, presentation.** The transcript of Backus's talk at the same conference, same volume, pp. 45-66. <https://softwarepreservation.computerhistory.org/FORTRAN/paper/p45-backus.pdf>
- **Preliminary Report 1954.** J. W. Backus et al., *Preliminary Report, Specifications for the IBM Mathematical FORmula TRANslating System, FORTRAN*, IBM, 10 November 1954. <https://softwarepreservation.computerhistory.org/FORTRAN/BackusEtAl-Preliminary%20Report-1954.pdf>
- **Manual 1956.** *The FORTRAN Automatic Coding System for the IBM 704 EDPM: Programmer's Reference Manual*, IBM, 15 October 1956. <https://archive.computerhistory.org/resources/text/Fortran/102649787.05.01.acc.pdf>
- **Backus et al. 1957.** J. W. Backus, R. J. Beeber, S. Best, R. Goldberg, L. M. Haibt, H. L. Herrick, R. A. Nelson, D. Sayre, P. B. Sheridan, H. Stern, I. Ziller, R. A. Hughes and R. Nutt, "The FORTRAN Automatic Coding System", Proceedings of the Western Joint Computer Conference, Los Angeles, February 1957, pp. 188-198. <https://archive.computerhistory.org/resources/text/Fortran/102663113.05.01.acc.pdf>
- **Backus 1978.** John Backus, "Can Programming Be Liberated from the von Neumann Style? A Functional Style and Its Algebra of Programs" (1977 Turing Award Lecture), Communications of the ACM 21(8), 1978, pp. 613-641. <https://dl.acm.org/doi/10.1145/359576.359579>
- **Haibt 2001.** Lois Haibt, oral history conducted by Janet Abbate, IEEE History Center, 2 August 2001. <https://ethw.org/Oral-History:Lois_Haibt> (paraphrased here, not quoted).
- **Fortran 2018 draft.** ISO/IEC 1539-1:2018 final working draft J3/18-007r1, 28 August 2018, clauses 10.1.5.2.4 and 15.5.2.13 and the introduction. <https://j3-fortran.org/doc/year/18/18-007r1.pdf>
- **GNU Fortran manual,** "Options for Code Generation Conventions" (`-fno-protect-parens`), and the GCC manual, "Optimize Options" (`-ffp-contract`). <https://gcc.gnu.org/onlinedocs/>
- **Seven Ages.** Michael Metcalf et al., "The Seven Ages of Fortran", Journal of Computer Science & Technology 11(1), April 2011. <https://fortran.bcs.org/2011/JCST-Apr11-1.pdf>
- **Moler.** Cleve Moler, "The Origins of MATLAB", MathWorks. <https://www.mathworks.com/company/technical-articles/the-origins-of-matlab.html>
- **Netlib.** "The Netlib Mathematical Software Repository". <https://netlib.org/srwn/srwn21.html>
- **LAPACK.** LAPACK home page and FAQ. <https://www.netlib.org/lapack/>
- **BLAS.** J. Dongarra, "Basic Linear Algebra Subprograms" (CRC handbook chapter, 2005), <https://netlib.org/utk/people/JackDongarra/PAPERS/CRC-BLAS-2005.pdf>, whose reference list gives the three BLAS papers: Lawson, Hanson, Kincaid and Krogh, ACM TOMS 5:308-323 (1979); Dongarra, Du Croz, Hammarling and Hanson, ACM TOMS 14:1-17 (1988); Dongarra, Du Croz, Duff and Hammarling, ACM TOMS 16:1-17 (1990).
- **Lynch 2008.** Peter Lynch, "The ENIAC Forecasts: A Re-creation", Bulletin of the American Meteorological Society 89(1), 2008, pp. 45-55. <https://maths.ucd.ie/~plynch/Publications/ENIAC-BAMS-08.pdf>
- **WRF.** Weather Research and Forecasting model users' guide, "Compiling". <https://www2.mmm.ucar.edu/wrf/site/users_guide/compiling.html>
- **SciPy issue 18566.** "META: FORTRAN Code inventory", SciPy project, closed 18 December 2025. <https://github.com/scipy/scipy/issues/18566>
- **Hoefler and Belli, 2015.** Torsten Hoefler and Roberto Belli, "Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results", SC '15, ACM, 2015. <https://dl.acm.org/doi/10.1145/2807591.2807644>
