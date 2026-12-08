!> Wave 8 benchmark harness, exact model FLOP/byte accounting, and hand-written
!> Fortran STREAM bandwidth probe (K18, docs/math/05-cost.md).
!>
!> Contract:
!>   - Rates follow llama-bench: rate_r = 1e9 * n_tokens / t_ns; report is the
!>     mean of repetition rates and sample standard deviation (divisor n - 1).
!>   - Clock uses system_clock with int64 count_rate; zero or negative deltas
!>     abort the measurement cleanly (never emit bogus infinity rates).
!>   - Rows without a non-empty parity_status are rejected by ft_bench_print_table.
!>   - Achieved bandwidth fraction = tg * B(t) / B_mem; intensity = F(t) / B(t).
module ft_bench
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, &
                     ft_ggml_type_name
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  use ft_kv_cache, only: FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK
  use ft_model, only: ft_model_t, ft_weight_2d_t
  implicit none
  private

  public :: ft_model_accounting_t, ft_stream_result_t, ft_bench_stats_t, &
            ft_bench_row_t, ft_dist_drift_t
  public :: ft_model_account, ft_flops_per_token, ft_bytes_per_token
  public :: ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
            ft_bench_print_model_header, ft_compute_logit_drift, &
            ft_bench_print_drift_table

  type :: ft_model_accounting_t
    integer(int64) :: n_params = 0_int64
    integer(int64) :: n_active_params = 0_int64
    integer(int64) :: n_matvec_elems = 0_int64
    integer(int64) :: weights_read_bytes = 0_int64
    integer(int64) :: kv_bytes_per_pos = 0_int64
    integer(int64) :: attn_flops_per_pos = 0_int64
    real(real64)   :: crossover_pos = 0.0_real64
    real(real64)   :: kv_crossover_pos = 0.0_real64
    real(real64)   :: effective_bpw = 0.0_real64
  end type ft_model_accounting_t

  type :: ft_dist_drift_t
    character(len=:), allocatable :: label
    real(real64)   :: max_abs = 0.0_real64
    real(real64)   :: rms = 0.0_real64
    real(real64)   :: one_minus_cos = 0.0_real64
    real(real64)   :: kl_div = 0.0_real64
    integer(int32) :: top1_id = -1_int32
    real(real32)   :: margin = 0.0_real32
    logical        :: top1_match = .false.
    real(real64)   :: speedup = 1.0_real64
  end type ft_dist_drift_t

  type :: ft_stream_result_t
    integer(int64) :: n_elems = 0_int64
    integer        :: n_reps = 0
    real(real64)   :: clock_res_ns = 0.0_real64
    real(real64)   :: copy_gb_s = 0.0_real64
    real(real64)   :: triad_gb_s = 0.0_real64
    real(real64)   :: best_gb_s = 0.0_real64
    real(real64)   :: checksum = 0.0_real64
  end type ft_stream_result_t

  type :: ft_bench_stats_t
    integer      :: n_reps = 0
    real(real64) :: mean_tok_s = 0.0_real64
    real(real64) :: stdev_tok_s = 0.0_real64
    real(real64) :: min_tok_s = 0.0_real64
    real(real64) :: max_tok_s = 0.0_real64
  end type ft_bench_stats_t

  type :: ft_bench_row_t
    character(len=:), allocatable :: label
    character(len=:), allocatable :: test_name
    character(len=:), allocatable :: parity_status
    integer      :: n_reps = 0
    integer      :: warmup_reps = 0
    integer      :: ctx_pos = 0
    real(real64) :: mean_tok_s = 0.0_real64
    real(real64) :: stdev_tok_s = 0.0_real64
    real(real64) :: achieved_gb_s = 0.0_real64
    real(real64) :: bw_fraction = 0.0_real64
    real(real64) :: intensity_flop_b = 0.0_real64
    real(real64) :: clock_res_ns = 0.0_real64
  end type ft_bench_row_t

contains

  pure integer(int64) function weight_bytes(w) result(nb)
    type(ft_weight_2d_t), intent(in) :: w

    select case (w%ggml_type)
    case (GGML_TYPE_F32)
      nb = 4_int64 * int(w%n_in, int64) * int(w%n_out, int64)
    case (GGML_TYPE_F16, GGML_TYPE_BF16)
      nb = 2_int64 * int(w%n_in, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q8_0)
      nb = int(w%n_in / FT_QK8_0, int64) * int(FT_Q8_0_BYTES, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q4_0)
      nb = int(w%n_in / FT_QK4_0, int64) * int(FT_Q4_0_BYTES, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q5_0)
      nb = int(w%n_in / FT_QK5_0, int64) * int(FT_Q5_0_BYTES, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q4_K)
      nb = int(w%n_in / FT_QK_K, int64) * int(FT_Q4_K_BYTES, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q5_K)
      nb = int(w%n_in / FT_QK_K, int64) * int(FT_Q5_K_BYTES, int64) * int(w%n_out, int64)
    case (GGML_TYPE_Q6_K)
      nb = int(w%n_in / FT_QK_K, int64) * int(FT_Q6_K_BYTES, int64) * int(w%n_out, int64)
    case default
      nb = 0_int64
    end select
  end function weight_bytes

  pure integer(int64) function weight_row_bytes(w) result(nb)
    type(ft_weight_2d_t), intent(in) :: w
    if (w%n_out <= 0) then
      nb = 0_int64
    else
      nb = weight_bytes(w) / int(w%n_out, int64)
    end if
  end function weight_row_bytes

  !> Exact parameter, FLOP, and byte accounting matching docs/math/05-cost.md.
  pure subroutine ft_model_account(model, kv_dtype, acct)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: kv_dtype
    type(ft_model_accounting_t), intent(out) :: acct
    integer :: l, b_kv, n_exp, n_used
    integer(int64) :: d, n_h, n_kv, d_h, n_l, p_layer, m_layer, m_total, b_weights, e_elems, e_bytes

    d    = int(model%hp%n_embd, int64)
    n_h  = int(model%hp%n_heads, int64)
    n_kv = int(model%hp%n_kv_heads, int64)
    d_h  = int(model%hp%d_head, int64)
    n_l  = int(model%hp%n_layers, int64)

    p_layer = 0_int64
    m_layer = 0_int64
    m_total = 0_int64
    b_weights = 0_int64
    do l = 1, model%hp%n_layers
      m_layer = m_layer + int(model%layers(l)%wq%n_in, int64) * int(model%layers(l)%wq%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wk%n_in, int64) * int(model%layers(l)%wk%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wv%n_in, int64) * int(model%layers(l)%wv%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wo%n_in, int64) * int(model%layers(l)%wo%n_out, int64)
      m_total = m_total + int(model%layers(l)%wq%n_in, int64) * int(model%layers(l)%wq%n_out, int64)
      m_total = m_total + int(model%layers(l)%wk%n_in, int64) * int(model%layers(l)%wk%n_out, int64)
      m_total = m_total + int(model%layers(l)%wv%n_in, int64) * int(model%layers(l)%wv%n_out, int64)
      m_total = m_total + int(model%layers(l)%wo%n_in, int64) * int(model%layers(l)%wo%n_out, int64)

      p_layer = p_layer + 2_int64 * d
      b_weights = b_weights + weight_bytes(model%layers(l)%wq) + weight_bytes(model%layers(l)%wk) + &
                              weight_bytes(model%layers(l)%wv) + weight_bytes(model%layers(l)%wo) + &
                              8_int64 * d

      if (model%layers(l)%is_moe) then
        n_exp = model%hp%n_experts
        n_used = model%hp%n_experts_used
        m_layer = m_layer + int(model%layers(l)%wmoe_gate%n_in, int64) * int(model%layers(l)%wmoe_gate%n_out, int64)
        m_total = m_total + int(model%layers(l)%wmoe_gate%n_in, int64) * int(model%layers(l)%wmoe_gate%n_out, int64)
        b_weights = b_weights + weight_bytes(model%layers(l)%wmoe_gate)
        if (allocated(model%layers(l)%wgate_exps) .and. n_exp > 0) then
          e_elems = int(model%layers(l)%wgate_exps(1)%n_in, int64) * int(model%layers(l)%wgate_exps(1)%n_out, int64) + &
                    int(model%layers(l)%wup_exps(1)%n_in, int64)   * int(model%layers(l)%wup_exps(1)%n_out, int64) + &
                    int(model%layers(l)%wdown_exps(1)%n_in, int64) * int(model%layers(l)%wdown_exps(1)%n_out, int64)
          e_bytes = weight_bytes(model%layers(l)%wgate_exps(1)) + &
                    weight_bytes(model%layers(l)%wup_exps(1)) + &
                    weight_bytes(model%layers(l)%wdown_exps(1))
          m_layer = m_layer + int(n_used, int64) * e_elems
          m_total = m_total + int(n_exp, int64)  * e_elems
          b_weights = b_weights + int(n_used, int64) * e_bytes
        end if
      else
        e_elems = int(model%layers(l)%wgate%n_in, int64) * int(model%layers(l)%wgate%n_out, int64) + &
                  int(model%layers(l)%wup%n_in, int64)   * int(model%layers(l)%wup%n_out, int64) + &
                  int(model%layers(l)%wdown%n_in, int64) * int(model%layers(l)%wdown%n_out, int64)
        m_layer = m_layer + e_elems
        m_total = m_total + e_elems
        b_weights = b_weights + weight_bytes(model%layers(l)%wgate) + weight_bytes(model%layers(l)%wup) + &
                                weight_bytes(model%layers(l)%wdown)
      end if
      if (allocated(model%layers(l)%bq)) then
        p_layer = p_layer + int(size(model%layers(l)%bq), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bq), int64)
      end if
      if (allocated(model%layers(l)%bk)) then
        p_layer = p_layer + int(size(model%layers(l)%bk), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bk), int64)
      end if
      if (allocated(model%layers(l)%bv)) then
        p_layer = p_layer + int(size(model%layers(l)%bv), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bv), int64)
      end if
      if (allocated(model%layers(l)%bo)) then
        p_layer = p_layer + int(size(model%layers(l)%bo), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bo), int64)
      end if
      if (allocated(model%layers(l)%bgate)) then
        p_layer = p_layer + int(size(model%layers(l)%bgate), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bgate), int64)
      end if
      if (allocated(model%layers(l)%bup)) then
        p_layer = p_layer + int(size(model%layers(l)%bup), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bup), int64)
      end if
      if (allocated(model%layers(l)%attn_q_norm)) then
        p_layer = p_layer + int(size(model%layers(l)%attn_q_norm), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%attn_q_norm), int64)
      end if
      if (allocated(model%layers(l)%attn_k_norm)) then
        p_layer = p_layer + int(size(model%layers(l)%attn_k_norm), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%attn_k_norm), int64)
      end if
      if (allocated(model%layers(l)%bdown)) then
        p_layer = p_layer + int(size(model%layers(l)%bdown), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bdown), int64)
      end if
    end do

    ! Output projection + final norm + 1 embedding row gather
    if (model%hp%tied_embeddings) then
      acct%n_matvec_elems = m_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64)
      acct%n_params = m_total + p_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64) + d
      acct%n_active_params = m_layer + p_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64) + d
      b_weights = b_weights + weight_bytes(model%token_embd) + 4_int64 * d + weight_row_bytes(model%token_embd)
    else
      acct%n_matvec_elems = m_layer + int(model%output_weight%n_in, int64) * int(model%output_weight%n_out, int64)
      acct%n_params = m_total + p_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64) + &
                      int(model%output_weight%n_in, int64) * int(model%output_weight%n_out, int64) + d
      acct%n_active_params = m_layer + p_layer + int(model%output_weight%n_in, int64) * int(model%output_weight%n_out, int64) + d
      b_weights = b_weights + weight_bytes(model%output_weight) + 4_int64 * d + weight_row_bytes(model%token_embd)
    end if
    acct%weights_read_bytes = b_weights

    if (kv_dtype == FT_KV_Q8_0) then
      acct%kv_bytes_per_pos = 2_int64 * n_l * n_kv * &
        (d_h + 2_int64 * ((d_h + int(FT_KV_Q8_BLK, int64) - 1_int64) / int(FT_KV_Q8_BLK, int64)))
    else if (kv_dtype == FT_KV_F16) then
      b_kv = 2
      acct%kv_bytes_per_pos = 2_int64 * n_l * n_kv * d_h * int(b_kv, int64)
    else
      b_kv = 4
      acct%kv_bytes_per_pos = 2_int64 * n_l * n_kv * d_h * int(b_kv, int64)
    end if
    acct%attn_flops_per_pos = 4_int64 * n_l * n_h * d_h
    if (acct%attn_flops_per_pos > 0_int64) then
      acct%crossover_pos = real(2_int64 * acct%n_matvec_elems, real64) / real(acct%attn_flops_per_pos, real64)
    else
      acct%crossover_pos = 0.0_real64
    end if
    if (acct%kv_bytes_per_pos > 0_int64) then
      acct%kv_crossover_pos = real(acct%weights_read_bytes, real64) / real(acct%kv_bytes_per_pos, real64)
    else
      acct%kv_crossover_pos = 0.0_real64
    end if
    if (acct%n_matvec_elems > 0_int64) then
      acct%effective_bpw = 8.0_real64 * real(acct%weights_read_bytes, real64) / real(acct%n_matvec_elems, real64)
    else
      acct%effective_bpw = 0.0_real64
    end if
  end subroutine ft_model_account

  !> F(t) = 2M + 4*L*H*d_h*t FLOPs per generated token at context length t.
  pure integer(int64) function ft_flops_per_token(acct, ctx_t) result(f)
    type(ft_model_accounting_t), intent(in) :: acct
    integer, intent(in) :: ctx_t
    f = 2_int64 * acct%n_matvec_elems + acct%attn_flops_per_pos * int(max(0, ctx_t), int64)
  end function ft_flops_per_token

  !> B(t) = weights_read + one embedding row + 2*L*H_kv*d_h*b_kv*(t + 1).
  pure integer(int64) function ft_bytes_per_token(acct, ctx_t) result(b)
    type(ft_model_accounting_t), intent(in) :: acct
    integer, intent(in) :: ctx_t
    b = acct%weights_read_bytes + acct%kv_bytes_per_pos * int(max(0, ctx_t) + 1, int64)
  end function ft_bytes_per_token

  !> Hand-written Fortran STREAM copy (16 B/elem) and triad (24 B/elem) bandwidth probe.
  subroutine ft_stream_probe(n_elems, n_reps, res, status)
    integer(int64), intent(in) :: n_elems
    integer, intent(in) :: n_reps
    type(ft_stream_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    real(real64), allocatable :: a(:), b(:), c(:)
    real(real64), parameter :: ALPHA = 3.0_real64
    integer(int64) :: i, t0, t1, rate, dt
    integer :: r
    real(real64) :: secs, gb_s, best_copy, best_triad

    if (n_elems <= 0_int64 .or. n_elems > 134217728_int64 .or. n_reps <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid STREAM probe dimensions or repetitions")
      return
    end if

    call system_clock(count_rate=rate)
    if (rate <= 0_int64) then
      status = ft_status_err(FT_ERR_LIMIT, "system_clock unavailable (count_rate <= 0)")
      return
    end if

    allocate (a(n_elems), b(n_elems), c(n_elems))
    do i = 1_int64, n_elems
      a(i) = 1.0_real64
      b(i) = 2.0_real64
      c(i) = 0.5_real64
    end do

    ! Warm-up pass
    do i = 1_int64, n_elems
      a(i) = b(i) + ALPHA * c(i)
    end do

    best_copy = 0.0_real64
    best_triad = 0.0_real64
    do r = 1, n_reps
      call system_clock(count=t0)
      do i = 1_int64, n_elems
        c(i) = a(i)
      end do
      call system_clock(count=t1)
      dt = t1 - t0
      if (dt > 0_int64) then
        secs = real(dt, real64) / real(rate, real64)
        gb_s = (16.0_real64 * real(n_elems, real64)) / (secs * 1.0e9_real64)
        if (gb_s > best_copy) best_copy = gb_s
      end if

      call system_clock(count=t0)
      do i = 1_int64, n_elems
        a(i) = b(i) + ALPHA * c(i)
      end do
      call system_clock(count=t1)
      dt = t1 - t0
      if (dt > 0_int64) then
        secs = real(dt, real64) / real(rate, real64)
        gb_s = (24.0_real64 * real(n_elems, real64)) / (secs * 1.0e9_real64)
        if (gb_s > best_triad) best_triad = gb_s
      end if
    end do

    res%n_elems      = n_elems
    res%n_reps       = n_reps
    res%clock_res_ns = 1.0e9_real64 / real(rate, real64)
    res%copy_gb_s    = best_copy
    res%triad_gb_s   = best_triad
    res%best_gb_s    = max(best_copy, best_triad)
    res%checksum     = a(1) + a(n_elems) + c(n_elems)

    deallocate (a, b, c)
    if (res%best_gb_s <= 0.0_real64) then
      status = ft_status_err(FT_ERR_LIMIT, "STREAM probe measured zero elapsed clock ticks")
      return
    end if
    status = ft_status_ok()
  end subroutine ft_stream_probe

  !> Compute mean of repetition rates and sample standard deviation (divisor n - 1),
  !> matching llama-bench (docs/math/05-cost.md Section 5.7).
  pure subroutine ft_bench_compute_stats(rates, n_reps, stats, status)
    real(real64), contiguous, intent(in) :: rates(:)
    integer, intent(in) :: n_reps
    type(ft_bench_stats_t), intent(out) :: stats
    type(ft_status_t), intent(out) :: status
    integer :: i
    real(real64) :: s, var, d

    if (n_reps <= 0 .or. size(rates) < n_reps) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid repetition count for benchmark stats")
      return
    end if
    s = 0.0_real64
    stats%min_tok_s = rates(1)
    stats%max_tok_s = rates(1)
    do i = 1, n_reps
      if (.not. ieee_is_finite(rates(i))) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "benchmark rate must be finite")
        return
      end if
      if (rates(i) <= 0.0_real64) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "benchmark rate must be strictly positive")
        return
      end if
      s = s + rates(i)
      if (rates(i) < stats%min_tok_s) stats%min_tok_s = rates(i)
      if (rates(i) > stats%max_tok_s) stats%max_tok_s = rates(i)
    end do
    stats%n_reps = n_reps
    stats%mean_tok_s = s / real(n_reps, real64)

    if (n_reps >= 2) then
      var = 0.0_real64
      do i = 1, n_reps
        d = rates(i) - stats%mean_tok_s
        var = var + d * d
      end do
      stats%stdev_tok_s = sqrt(var / real(n_reps - 1, real64))
    else
      stats%stdev_tok_s = 0.0_real64
    end if
    status = ft_status_ok()
  end subroutine ft_bench_compute_stats

  !> Print an 80-column K18 benchmark receipt table.
  !> Policy gate: rejects any row with an empty parity_status (docs/math/05-cost.md 5.7).
  subroutine ft_bench_print_table(rows, n_rows, stream_res, unit, status)
    type(ft_bench_row_t), intent(in) :: rows(:)
    integer, intent(in) :: n_rows, unit
    type(ft_stream_result_t), intent(in) :: stream_res
    type(ft_status_t), intent(out) :: status
    integer :: i
    character(len=14) :: lbl_col, tst_col, par_col
    character(len=5) :: pub_tag

    if (n_rows <= 0 .or. size(rows) < n_rows) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "no benchmark rows to print")
      return
    end if
    do i = 1, n_rows
      if (.not. allocated(rows(i)%parity_status)) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "benchmark row rejected: missing parity status")
        return
      end if
      if (len_trim(rows(i)%parity_status) == 0) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "benchmark row rejected: empty parity status")
        return
      end if
    end do

    write (unit, '(a)') "=============================================================================="
    write (unit, '(a)') "FORTRANSFORMER K18 BENCHMARK & ROOFLINE RECEIPT"
    write (unit, '(a)') "=============================================================================="
    write (unit, '(a,f7.2,a,f7.2,a,f6.1,a)') &
      "  STREAM probe   copy=", stream_res%copy_gb_s, " GB/s   triad=", stream_res%triad_gb_s, &
      " GB/s   clock=", stream_res%clock_res_ns, " ns"
    write (unit, '(a)') "--------------------------------------------------------------------------------"
    write (unit, '(a)') "  path           test     tok/s (mean+-sd)    GB/s   %BW   I(F/B) parity"
    write (unit, '(a)') "--------------------------------------------------------------------------------"
    do i = 1, n_rows
      lbl_col = "unknown"
      if (allocated(rows(i)%label)) lbl_col = rows(i)%label
      tst_col = "test"
      if (allocated(rows(i)%test_name)) tst_col = rows(i)%test_name
      par_col = rows(i)%parity_status
      if (rows(i)%n_reps >= 5) then
        pub_tag = "     "
      else
        pub_tag = " [n5]"
      end if
      write (unit, '(2x,a14,1x,a7,1x,f8.1,a,f6.1,1x,f6.2,1x,f5.1,a,1x,f5.2,1x,a12,a)') &
        lbl_col, tst_col, rows(i)%mean_tok_s, "+-", rows(i)%stdev_tok_s, &
        rows(i)%achieved_gb_s, rows(i)%bw_fraction * 100.0_real64, "%", &
        rows(i)%intensity_flop_b, par_col, trim(pub_tag)
    end do
    write (unit, '(a)') "================================================================================"
    status = ft_status_ok()
  end subroutine ft_bench_print_table

  !> Print exact model roofline & memory-hierarchy accounting header.
  subroutine ft_bench_print_model_header(model, acct, ctx_t, kv_dtype, unit)
    type(ft_model_t), intent(in) :: model
    type(ft_model_accounting_t), intent(in) :: acct
    integer, intent(in) :: ctx_t, kv_dtype, unit
    integer(int64) :: f_tok, b_tok
    real(real64) :: comp_ratio
    character(len=3) :: kv_lbl

    f_tok = ft_flops_per_token(acct, ctx_t)
    b_tok = ft_bytes_per_token(acct, ctx_t)
    if (acct%effective_bpw > 0.0_real64) then
      comp_ratio = 32.0_real64 / acct%effective_bpw
    else
      comp_ratio = 1.0_real64
    end if
    if (kv_dtype == FT_KV_Q8_0) then
      kv_lbl = "Q8 "
    else if (kv_dtype == FT_KV_F16) then
      kv_lbl = "F16"
    else
      kv_lbl = "F32"
    end if

    write (unit, '(a)') "=============================================================================="
    write (unit, '(a)') "FORTRANSFORMER MODEL ROOFLINE & ACCOUNTING SUMMARY"
    write (unit, '(a)') "=============================================================================="
    write (unit, '(a,a,a,a,a,a)') "  model          ", model%hp%name, &
      "   arch=", model%hp%arch, "   embd=", ft_ggml_type_name(model%token_embd%ggml_type)
    write (unit, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0)') "  geometry       L=", &
      model%hp%n_layers, "  d=", model%hp%n_embd, "  H=", model%hp%n_heads, &
      ":", model%hp%n_kv_heads, "  d_h=", model%hp%d_head, &
      "  d_ff=", model%hp%n_ff, "  V=", model%hp%n_vocab
    if (model%hp%n_experts > 0) then
      write (unit, '(a,i0,a,i0,a,i0,a,f8.2,a)') "  moe_routing    experts=", &
        model%hp%n_experts, "  used=", model%hp%n_experts_used, &
        "  d_ff_exp=", model%hp%n_ff_exp, &
        "  active_P=", real(acct%n_active_params, real64) / 1.0e6_real64, " M"
    end if
    write (unit, '(a,f8.2,a,f8.2,a,f5.2,a,f4.2,a)') "  params / size  P=", &
      real(acct%n_params, real64) / 1.0e6_real64, " M   read=", &
      real(acct%weights_read_bytes, real64) / 1.0e6_real64, " MB   eff=", &
      acct%effective_bpw, " bpw (", comp_ratio, "x vs F32)"
    write (unit, '(a,f8.2,a,f8.2,a,f5.2,a)') "  work / token   F(t)=", &
      real(f_tok, real64) / 1.0e6_real64, " MFLOP   B(t)=", &
      real(b_tok, real64) / 1.0e6_real64, " MB   I=F/B=", &
      real(f_tok, real64) / real(max(1_int64, b_tok), real64), " FLOP/B"
    write (unit, '(a,a,a,f7.1,a,f8.0,a,f8.0,a)') "  crossover      kv=", kv_lbl, &
      " (", real(acct%kv_bytes_per_pos, real64) / 1024.0_real64, " KiB/tok)   t*(FLOP)=", &
      acct%crossover_pos, "   t*(KV)=", acct%kv_crossover_pos, " tok"
  end subroutine ft_bench_print_model_header

  !> Compute exact logit-space & softmax distribution drift metrics vs reference logits:
  !> max|du|, RMS(du), 1 - cos(u,v), KL(p_ref || p_test) in nats, top-1 id and margin.
  pure subroutine ft_compute_logit_drift(ref_logits, test_logits, n, label, speedup, drift)
    real(real32), contiguous, intent(in) :: ref_logits(:), test_logits(:)
    integer, intent(in) :: n
    character(len=*), intent(in) :: label
    real(real64), intent(in) :: speedup
    type(ft_dist_drift_t), intent(out) :: drift
    integer :: i
    integer(int32) :: r_top1, t_top1
    real(real32) :: r_m1, t_m1, t_m2, rv, tv
    real(real64) :: d, max_d, sum_sq, dot_uv, norm_u, norm_v, cos_uv
    real(real64) :: max_r, max_t, zr, zt, pr, pt, kl
    logical :: have_r, have_t, have_t2

    drift%label = label
    drift%speedup = speedup
    if (n <= 0) return

    max_d = 0.0_real64
    sum_sq = 0.0_real64
    dot_uv = 0.0_real64
    norm_u = 0.0_real64
    norm_v = 0.0_real64
    max_r = -huge(1.0_real64)
    max_t = -huge(1.0_real64)
    r_top1 = 0_int32; r_m1 = -huge(1.0_real32)
    t_top1 = 0_int32; t_m1 = -huge(1.0_real32); t_m2 = -huge(1.0_real32)
    have_r = .false.; have_t = .false.; have_t2 = .false.

    do i = 1, n
      rv = ref_logits(i)
      tv = test_logits(i)
      if (.not. ieee_is_finite(rv)) rv = 0.0_real32
      if (.not. ieee_is_finite(tv)) tv = 0.0_real32
      d = real(tv, real64) - real(rv, real64)
      if (abs(d) > max_d) max_d = abs(d)
      sum_sq = sum_sq + d * d
      dot_uv = dot_uv + real(rv, real64) * real(tv, real64)
      norm_u = norm_u + real(rv, real64) * real(rv, real64)
      norm_v = norm_v + real(tv, real64) * real(tv, real64)
      if (.not. have_r .or. real(rv, real64) > max_r) then
        max_r = real(rv, real64)
      end if
      if (.not. have_t .or. real(tv, real64) > max_t) then
        max_t = real(tv, real64)
      end if
      if (.not. have_r .or. rv > r_m1) then
        r_m1 = rv; r_top1 = int(i - 1, int32); have_r = .true.
      end if
      if (.not. have_t) then
        t_m1 = tv; t_top1 = int(i - 1, int32); have_t = .true.
      else if (tv > t_m1) then
        t_m2 = t_m1; have_t2 = .true.
        t_m1 = tv; t_top1 = int(i - 1, int32)
      else if (.not. have_t2 .or. tv > t_m2) then
        t_m2 = tv; have_t2 = .true.
      end if
    end do

    zr = 0.0_real64; zt = 0.0_real64
    do i = 1, n
      rv = ref_logits(i); if (.not. ieee_is_finite(rv)) rv = -huge(1.0_real32) * 0.5_real32
      tv = test_logits(i); if (.not. ieee_is_finite(tv)) tv = -huge(1.0_real32) * 0.5_real32
      zr = zr + exp(max(-700.0_real64, real(rv, real64) - max_r))
      zt = zt + exp(max(-700.0_real64, real(tv, real64) - max_t))
    end do
    kl = 0.0_real64
    if (zr > 0.0_real64 .and. zt > 0.0_real64) then
      do i = 1, n
        rv = ref_logits(i); if (.not. ieee_is_finite(rv)) rv = -huge(1.0_real32) * 0.5_real32
        tv = test_logits(i); if (.not. ieee_is_finite(tv)) tv = -huge(1.0_real32) * 0.5_real32
        pr = exp(max(-700.0_real64, real(rv, real64) - max_r)) / zr
        if (pr > 1.0e-30_real64) then
          pt = exp(max(-700.0_real64, real(tv, real64) - max_t)) / zt
          if (pt > 1.0e-300_real64) then
            kl = kl + pr * log(pr / pt)
          end if
        end if
      end do
    end if

    if (norm_u > 0.0_real64 .and. norm_v > 0.0_real64) then
      cos_uv = dot_uv / (sqrt(norm_u) * sqrt(norm_v))
    else
      cos_uv = 1.0_real64
    end if

    drift%max_abs       = max_d
    drift%rms           = sqrt(sum_sq / real(n, real64))
    drift%one_minus_cos = max(0.0_real64, 1.0_real64 - cos_uv)
    drift%kl_div        = max(0.0_real64, kl)
    drift%top1_id       = t_top1
    if (have_t2) then
      drift%margin      = t_m1 - t_m2
    else
      drift%margin      = huge(1.0_real32)
    end if
    drift%top1_match    = (t_top1 == r_top1)
  end subroutine ft_compute_logit_drift

  !> Print live logit & KL-divergence parity matrix alongside speedup vs reference.
  subroutine ft_bench_print_drift_table(drifts, n_rows, unit)
    type(ft_dist_drift_t), intent(in) :: drifts(:)
    integer, intent(in) :: n_rows, unit
    integer :: i
    character(len=12) :: lbl
    character(len=5) :: tag

    write (unit, '(a)') "NUMERICAL PARITY & DISTRIBUTION DRIFT MATRIX (vs ref-f32kv, full vocab)"
    write (unit, '(a)') "--------------------------------------------------------------------------------"
    write (unit, '(a)') "  path          max|dlogit|  RMS(dlogit)  1-cos      KL(p||q)   top1   margin  speedup"
    write (unit, '(a)') "--------------------------------------------------------------------------------"
    do i = 1, n_rows
      lbl = "unknown"
      if (allocated(drifts(i)%label)) lbl = drifts(i)%label
      if (drifts(i)%top1_match) then
        tag = "MATCH"
      else
        tag = "DIFF "
      end if
      write (unit, '(2x,a12,2x,es10.3,3x,es10.3,3x,es9.2,2x,es9.2,1x,a5,1x,f6.3,1x,f6.2,a)') &
        lbl, drifts(i)%max_abs, drifts(i)%rms, drifts(i)%one_minus_cos, &
        drifts(i)%kl_div, tag, drifts(i)%margin, drifts(i)%speedup, "x"
    end do
    write (unit, '(a)') "================================================================================"
  end subroutine ft_bench_print_drift_table

end module ft_bench
