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
  use ft_kinds, only: int64, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, &
                     GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES
  use ft_kv_cache, only: FT_KV_F16
  use ft_model, only: ft_model_t, ft_weight_2d_t
  implicit none
  private

  public :: ft_model_accounting_t, ft_stream_result_t, ft_bench_stats_t, ft_bench_row_t
  public :: ft_model_account, ft_flops_per_token, ft_bytes_per_token
  public :: ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table

  type :: ft_model_accounting_t
    integer(int64) :: n_params = 0_int64
    integer(int64) :: n_matvec_elems = 0_int64
    integer(int64) :: weights_read_bytes = 0_int64
    integer(int64) :: kv_bytes_per_pos = 0_int64
    integer(int64) :: attn_flops_per_pos = 0_int64
    real(real64)   :: crossover_pos = 0.0_real64
  end type ft_model_accounting_t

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
    integer :: l, b_kv
    integer(int64) :: d, n_h, n_kv, d_h, n_l, p_layer, m_layer, b_weights

    d    = int(model%hp%n_embd, int64)
    n_h  = int(model%hp%n_heads, int64)
    n_kv = int(model%hp%n_kv_heads, int64)
    d_h  = int(model%hp%d_head, int64)
    n_l  = int(model%hp%n_layers, int64)

    p_layer = 0_int64
    m_layer = 0_int64
    b_weights = 0_int64
    do l = 1, model%hp%n_layers
      m_layer = m_layer + int(model%layers(l)%wq%n_in, int64) * int(model%layers(l)%wq%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wk%n_in, int64) * int(model%layers(l)%wk%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wv%n_in, int64) * int(model%layers(l)%wv%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wo%n_in, int64) * int(model%layers(l)%wo%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wgate%n_in, int64) * int(model%layers(l)%wgate%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wup%n_in, int64) * int(model%layers(l)%wup%n_out, int64)
      m_layer = m_layer + int(model%layers(l)%wdown%n_in, int64) * int(model%layers(l)%wdown%n_out, int64)

      p_layer = p_layer + 2_int64 * d
      b_weights = b_weights + weight_bytes(model%layers(l)%wq) + weight_bytes(model%layers(l)%wk) + &
                              weight_bytes(model%layers(l)%wv) + weight_bytes(model%layers(l)%wo) + &
                              weight_bytes(model%layers(l)%wgate) + weight_bytes(model%layers(l)%wup) + &
                              weight_bytes(model%layers(l)%wdown) + 8_int64 * d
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
      if (allocated(model%layers(l)%bdown)) then
        p_layer = p_layer + int(size(model%layers(l)%bdown), int64)
        b_weights = b_weights + 4_int64 * int(size(model%layers(l)%bdown), int64)
      end if
    end do

    ! Output projection + final norm + 1 embedding row gather
    if (model%hp%tied_embeddings) then
      acct%n_matvec_elems = m_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64)
      acct%n_params = m_layer + p_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64) + d
      b_weights = b_weights + weight_bytes(model%token_embd) + 4_int64 * d + weight_row_bytes(model%token_embd)
    else
      acct%n_matvec_elems = m_layer + int(model%output_weight%n_in, int64) * int(model%output_weight%n_out, int64)
      acct%n_params = m_layer + p_layer + int(model%token_embd%n_in, int64) * int(model%token_embd%n_out, int64) + &
                      int(model%output_weight%n_in, int64) * int(model%output_weight%n_out, int64) + d
      b_weights = b_weights + weight_bytes(model%output_weight) + 4_int64 * d + weight_row_bytes(model%token_embd)
    end if
    acct%weights_read_bytes = b_weights

    if (kv_dtype == FT_KV_F16) then
      b_kv = 2
    else
      b_kv = 4
    end if
    acct%kv_bytes_per_pos = 2_int64 * n_l * n_kv * d_h * int(b_kv, int64)
    acct%attn_flops_per_pos = 4_int64 * n_l * n_h * d_h
    if (acct%attn_flops_per_pos > 0_int64) then
      acct%crossover_pos = real(2_int64 * acct%n_matvec_elems, real64) / real(acct%attn_flops_per_pos, real64)
    else
      acct%crossover_pos = 0.0_real64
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
    write (unit, '(a)') "------------------------------------------------------------------------------"
    write (unit, '(a)') "  path           test     tok/s (mean+-sd)  GB/s  %BW   I(F/B) parity"
    write (unit, '(a)') "------------------------------------------------------------------------------"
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
      write (unit, '(2x,a14,1x,a7,1x,f8.1,a,f5.1,1x,f5.2,1x,f5.1,a,1x,f5.2,1x,a12,a)') &
        lbl_col, tst_col, rows(i)%mean_tok_s, "+-", rows(i)%stdev_tok_s, &
        rows(i)%achieved_gb_s, rows(i)%bw_fraction * 100.0_real64, "%", &
        rows(i)%intensity_flop_b, par_col, trim(pub_tag)
    end do
    write (unit, '(a)') "=============================================================================="
    status = ft_status_ok()
  end subroutine ft_bench_print_table

end module ft_bench
