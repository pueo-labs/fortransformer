# Heritage

fortransformer is written in Fortran because of what Fortran was at its best: a language in which a scientist could write the equations, trust the compiler with the speed, and share small numerical kernels that other people could rely on. This page records that history with sources and says what each part of it means for the code. It is not a claim that the project reproduces that era. It is a set of habits borrowed on purpose.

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

The project is at an early stage. The entries below describe the intended practice, and the ROADMAP says in which wave each one lands.

| Value from the history | What it means in this project |
|---|---|
| Source that reads like the formula | Each kernel's header states the equation and the reference function it must agree with. Names follow the symbols in the equations. The reference forward pass is whole-array statements using intrinsics such as `matmul`, `dot_product`, `sum` and `maxval`. |
| Trust the compiler | The plain intrinsic version is the baseline. A hand-tuned kernel is kept only if it beats the baseline by a margin stated in advance, on every supported compiler, with parity unchanged (ROADMAP wave 7). The project does not link an external BLAS. |
| A person owns the whole program | The engine is one fpm library with a thin command line on top and no dependencies, so a reader can follow one token from the model file to the printed text. |
| Tested numerical kernels | Each kernel lives in a small module with one stated contract and its own test against the reference. The parity ladder is how contracts are checked. |
| Portable, reproducible numbers | The reproducibility contract (wave 11) already names its scope: model file, compiler and instruction set. Every flag that changes rounding is recorded. The project's own random number generator, planned for wave 9, exists for the same reason: the standard's `random_number` differs across compilers. |
| Programs that outlive their machines | GGUF files are read with standard stream I/O. Test files are pinned by hash and the reference llama.cpp commit is pinned in the repository. No dependencies, no C. |
| A run that ends in a printed result | Every run ends with a plain-text summary that includes the parity status, in the spirit of a line-printer listing. A sketch follows. |
| Built to last decades | Standard Fortran 2018 only, a checked language rule (issue #10), and fixtures that do not depend on any network service. |

## A run summary, sketched

This is a format sketch with placeholder values, not output from a measured run. It is planned for the end of every run.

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
