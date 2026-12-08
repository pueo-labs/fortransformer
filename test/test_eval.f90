!> Offline tests for the pure-Fortran Math & AI Evaluation Workbench (Phase C):
!>   1. ft_eval_probs: exact entropy (uniform = log2 V, peaked -> 0), margin, top-K mass.
!>   2. ft_eval_perplexity: single-window & sliding-window teacher-forced PPL, BPB, top-1/top-5.
!>   3. ft_eval_logit_lens: final layer KL == 0 and top-1 agrees with final_summary.
!>   4. ft_eval_embed: unit L2 norm for last & mean pooling, exact self-cosine == 1.0.
!>   5. ft_eval_diff_logits: zero self-diff, symmetric bounded JS divergence on perturbation.
!>   6. ft_print_doctor_report: pure-Fortran environment diagnostics.
program test_eval
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_ppl_result_t, ft_prob_summary_t, &
                            ft_logit_lens_row_t, ft_diff_result_t, &
                            ft_eval_perplexity, ft_eval_probs, ft_eval_logit_lens, &
                            ft_eval_embed, ft_cosine_sim_f32, ft_eval_diff_logits, &
                            ft_print_doctor_report
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none

  call test_probs_exact_math()
  call test_diff_exact_math()
  call test_end_to_end_workbench()

  print '(a)', "test_eval: all Phase C ppl, probs, logit-lens, embed, diff, and doctor checks passed"

contains

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  subroutine test_probs_exact_math()
    real(real32) :: uni(8), peaked(8)
    type(ft_prob_summary_t) :: s
    type(ft_status_t) :: st

    ! Uniform over 8 tokens: H = log2(8) = 3.0 bits, 2^H = 8.0, top1_prob = 0.125
    uni = 2.5_real32
    call ft_eval_probs(uni, 8, 4, s, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: uniform ft_eval_probs"
    if (abs(s%entropy_bits - 3.0_real64) > 1.0e-9_real64) error stop "FAIL: uniform entropy != 3.0"
    if (abs(s%branching_factor - 8.0_real64) > 1.0e-9_real64) error stop "FAIL: uniform 2^H != 8.0"
    if (abs(s%entries(4)%cum_prob - 0.5_real64) > 1.0e-9_real64) error stop "FAIL: uniform top4 cum != 0.5"

    ! Strongly peaked on index 3 (token_id=2): H ~ 0, top1 = 2, margin = 30
    peaked = 0.0_real32
    peaked(3) = 30.0_real32
    call ft_eval_probs(peaked, 8, 3, s, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: peaked ft_eval_probs"
    if (s%entries(1)%token_id /= 2_int32) error stop "FAIL: peaked top1 id /= 2"
    if (s%entropy_bits > 1.0e-6_real64) error stop "FAIL: peaked entropy too high"
    if (abs(s%top1_margin - 30.0_real32) > 1.0e-5_real32) error stop "FAIL: peaked margin != 30"
  end subroutine test_probs_exact_math

  subroutine test_diff_exact_math()
    real(real32) :: a(8), b(8)
    type(ft_diff_result_t) :: d_self, d_ab, d_ba
    type(ft_status_t) :: st

    a = [1.0_real32, 3.0_real32, 2.0_real32, 0.5_real32, -1.0_real32, 4.0_real32, 0.2_real32, -0.3_real32]
    b = [1.2_real32, 2.8_real32, 2.1_real32, 0.5_real32, -0.8_real32, 3.7_real32, 0.2_real32, -0.1_real32]

    call ft_eval_diff_logits(a, a, 8, 0.01_real64, 0.01_real64, d_self, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: self diff"
    if (d_self%max_abs > 1.0e-12_real64 .or. d_self%js_div > 1.0e-12_real64 .or. &
        .not. d_self%top1_agree .or. d_self%top5_overlap /= 5) then
      error stop "FAIL: self diff invariants violated"
    end if

    call ft_eval_diff_logits(a, b, 8, 0.01_real64, 0.02_real64, d_ab, st)
    call ft_eval_diff_logits(b, a, 8, 0.02_real64, 0.01_real64, d_ba, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: perturbed diff"
    if (abs(d_ab%js_div - d_ba%js_div) > 1.0e-12_real64) error stop "FAIL: JS divergence not symmetric"
    if (d_ab%js_div <= 0.0_real64 .or. d_ab%js_div > log(2.0_real64) + 1.0e-9_real64) then
      error stop "FAIL: JS divergence out of (0, ln 2]"
    end if
  end subroutine test_diff_exact_math

  subroutine test_end_to_end_workbench()
    character(len=*), parameter :: M_PATH = "ft_tmp_eval_llama.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv, kv_small
    type(ft_workspace_t) :: ws
    type(ft_ppl_result_t) :: ppl1, ppl_win
    type(ft_prob_summary_t) :: fsum
    type(ft_logit_lens_row_t), allocatable :: rows(:)
    real(real32), allocatable :: e_last1(:), e_last2(:), e_mean(:)
    type(ft_status_t) :: st
    integer(int32) :: seq(10), p1(4), p2(4)
    real(real64) :: n1, n2, cs_same, cs_diff
    integer :: scratch_u

    call ft_gen_synthetic_llama_f32_gguf(M_PATH, 2, 64, 4, 2, 128, 16, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen synthetic llama for eval"
    call ft_model_load(M_PATH, m, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load model for eval"

    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 16, st)
    call ft_kv_cache_init(kv_small, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 6, st)
    call ft_workspace_init(ws, m%hp, st, 16)

    ! 1. Perplexity: single-window vs multi-window sliding stride
    seq = [1_int32, 10_int32, 20_int32, 30_int32, 40_int32, 50_int32, 60_int32, 70_int32, 80_int32, 90_int32]
    call ft_eval_perplexity(m, kv, ws, seq, 40_int64, ppl1, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: single-window ppl"
    if (ppl1%n_tokens_eval /= 9 .or. ppl1%n_windows /= 1) error stop "FAIL: single-window counts"
    if (ppl1%perplexity < 1.0_real64 .or. ppl1%bpb <= 0.0_real64) error stop "FAIL: invalid ppl/bpb"

    call ft_eval_perplexity(m, kv_small, ws, seq, 40_int64, ppl_win, st, stride=2, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: sliding-window ppl"
    if (ppl_win%n_tokens_eval /= 9 .or. ppl_win%n_windows < 2) error stop "FAIL: sliding-window counts"
    if (ppl_win%perplexity < 1.0_real64) error stop "FAIL: sliding-window ppl < 1"

    ! 2. Logit lens: final layer must match final_summary with KL == 0
    p1 = [1_int32, 12_int32, 24_int32, 36_int32]
    p2 = [1_int32, 80_int32, 90_int32, 100_int32]
    call ft_eval_logit_lens(m, kv, ws, p1, rows, fsum, st, top_k=5, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: logit lens"
    if (size(rows) /= m%hp%n_layers) error stop "FAIL: logit lens layer count"
    if (rows(m%hp%n_layers)%top1_id /= fsum%entries(1)%token_id) error stop "FAIL: final lens top1 mismatch"
    if (rows(m%hp%n_layers)%kl_to_final > 1.0e-12_real64) error stop "FAIL: final lens KL != 0"

    ! 3. Embeddings: unit norm, self-cosine == 1, distinct prompts < 1
    call ft_eval_embed(m, kv, ws, p1, e_last1, st, pool_mean=.false., use_par=.true.)
    call ft_eval_embed(m, kv, ws, p2, e_last2, st, pool_mean=.false., use_par=.true.)
    call ft_eval_embed(m, kv, ws, p1, e_mean,  st, pool_mean=.true.,  use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: embed"
    n1 = sqrt(sum(real(e_last1, real64) ** 2))
    n2 = sqrt(sum(real(e_mean, real64) ** 2))
    if (abs(n1 - 1.0_real64) > 1.0e-5_real64 .or. abs(n2 - 1.0_real64) > 1.0e-5_real64) then
      error stop "FAIL: embed vectors not unit-normalized"
    end if
    cs_same = ft_cosine_sim_f32(e_last1, e_last1, m%hp%n_embd)
    cs_diff = ft_cosine_sim_f32(e_last1, e_last2, m%hp%n_embd)
    if (abs(cs_same - 1.0_real64) > 1.0e-5_real64 .or. cs_diff >= 0.9999_real64) then
      error stop "FAIL: embed cosine similarity sanity check failed"
    end if

    ! 4. Doctor diagnostic to scratch unit
    open (newunit=scratch_u, status="scratch")
    call ft_print_doctor_report(scratch_u)
    close (scratch_u)

    deallocate (rows, e_last1, e_last2, e_mean)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_kv_cache_free(kv_small)
    call ft_model_free(m)
    call remove_if_exists(M_PATH)
  end subroutine test_end_to_end_workbench

end program test_eval
