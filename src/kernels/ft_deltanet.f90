!> Wave 18 / Wave 14 Hybrid Linear-Recurrent Attention: Gated DeltaNet
!> (Yang et al. 2024/2025) in 100% standard Fortran 2018.
!>
!> Constant O(1)-memory per-token state recurrence per head h = 1..H:
!>   v_pred = (alpha_h * S_h) * k_h
!>   S_h   <- alpha_h * S_h + beta_h * (v_h - v_pred) * k_h^T
!>   o_h    = S_h * q_h
!> paired with causal short depthwise 1D convolution + SiLU and per-head L2 Q/K norm.
!>
!> Zero external dependencies, zero C, zero OpenMP/OpenACC directives.
!> Reference routines use explicit sequential loops with real64 accumulation
!> (no matmul, dot_product, or sum intrinsics).
module ft_deltanet
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_bytes, only: ft_safe_mul_i64
  use ft_math_portable, only: ft_exp_portable, ft_ln_portable, ft_silu_portable
  use ft_kernels_ref, only: ft_silu_f32_ref, ft_rmsnorm_f32_ref
  implicit none
  private

  public :: ft_deltanet_state_t
  public :: ft_deltanet_state_init, ft_deltanet_state_reset, &
            ft_deltanet_state_free, ft_deltanet_state_bytes
  public :: ft_conv1d_causal_step, ft_l2_norm_heads_ref
  public :: ft_deltanet_step_ref, ft_deltanet_step_dc, ft_deltanet_chunk_ref, ft_deltanet_chunk_dc
  public :: ft_delta_shape_t, ft_delta_work_t, ft_delta_mix, ft_delta_work_init, ft_delta_work_bytes, ft_sigmoid

  integer, parameter :: VALUE_LANES = 32 !! rows of one head's state updated together

  !> Constant-memory recurrent state for one Gated DeltaNet layer.
  !> Layout: state(d_v, d_k, n_heads) with d_v contiguous for stride-1 updates.
  type :: ft_deltanet_state_t
    integer :: n_heads = 0
    integer :: d_k = 0
    integer :: d_v = 0
    integer :: d_conv = 0
    integer :: d_conv_ch = 0
    integer(int64) :: n_steps = 0_int64
    real(real32), allocatable :: s(:, :, :)
    real(real32), allocatable :: conv_buf(:, :)
  end type ft_deltanet_state_t

  !> Sizes of one linear attention layer as used by Qwen3.5.
  type :: ft_delta_shape_t
    integer :: d = 0         ! width of one head
    integer :: key_heads = 0
    integer :: heads = 0     ! value heads, a multiple of key_heads
    integer :: kernel = 0    ! convolution length in tokens
  end type ft_delta_shape_t

  !> Projections of a block of tokens going in, the mixed values coming out, and
  !> scratch. Tokens are the last dimension.
  type :: ft_delta_work_t
    integer :: tokens = 0
    real(real32), allocatable :: qkv(:, :), z(:, :), alpha(:, :), beta(:, :), y(:, :)
    real(real32), allocatable :: past(:, :), act(:), q(:, :), k(:, :), v(:, :)
  end type ft_delta_work_t

contains

  subroutine ft_deltanet_state_init(st_obj, n_heads, d_k, d_v, d_conv, d_conv_ch, status)
    type(ft_deltanet_state_t), intent(out) :: st_obj
    integer, intent(in) :: n_heads, d_k, d_v, d_conv, d_conv_ch
    type(ft_status_t), intent(out) :: status
    integer(int64) :: n_elem, tmp
    integer :: astat
    logical :: ok

    if (n_heads <= 0 .or. d_k <= 0 .or. d_v <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "DeltaNet dimensions must be strictly positive")
      return
    end if
    if (d_conv < 0 .or. d_conv_ch < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "DeltaNet conv dimensions cannot be negative")
      return
    end if
    call ft_safe_mul_i64(int(d_v, int64), int(d_k, int64), tmp, ok)
    if (ok) call ft_safe_mul_i64(tmp, int(n_heads, int64), n_elem, ok)
    if (.not. ok .or. n_elem > 268435456_int64) then
      status = ft_status_err(FT_ERR_LIMIT, "DeltaNet state allocation exceeds safety limit")
      return
    end if

    allocate (st_obj%s(d_v, d_k, n_heads), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating DeltaNet recurrent state")
      return
    end if
    st_obj%s = 0.0_real32

    if (d_conv > 0 .and. d_conv_ch > 0) then
      allocate (st_obj%conv_buf(d_conv, d_conv_ch), stat=astat)
      if (astat /= 0) then
        deallocate (st_obj%s)
        status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating DeltaNet conv buffer")
        return
      end if
      st_obj%conv_buf = 0.0_real32
    end if

    st_obj%n_heads = n_heads
    st_obj%d_k = d_k
    st_obj%d_v = d_v
    st_obj%d_conv = d_conv
    st_obj%d_conv_ch = d_conv_ch
    st_obj%n_steps = 0_int64
    status = ft_status_ok()
  end subroutine ft_deltanet_state_init

  subroutine ft_deltanet_state_reset(st_obj)
    type(ft_deltanet_state_t), intent(inout) :: st_obj
    if (allocated(st_obj%s)) st_obj%s = 0.0_real32
    if (allocated(st_obj%conv_buf)) st_obj%conv_buf = 0.0_real32
    st_obj%n_steps = 0_int64
  end subroutine ft_deltanet_state_reset

  subroutine ft_deltanet_state_free(st_obj)
    type(ft_deltanet_state_t), intent(inout) :: st_obj
    if (allocated(st_obj%s)) deallocate (st_obj%s)
    if (allocated(st_obj%conv_buf)) deallocate (st_obj%conv_buf)
    st_obj%n_heads = 0
    st_obj%d_k = 0
    st_obj%d_v = 0
    st_obj%d_conv = 0
    st_obj%d_conv_ch = 0
    st_obj%n_steps = 0_int64
  end subroutine ft_deltanet_state_free

  pure integer(int64) function ft_deltanet_state_bytes(st_obj) result(n_bytes)
    type(ft_deltanet_state_t), intent(in) :: st_obj
    n_bytes = 4_int64 * int(st_obj%d_v, int64) * int(st_obj%d_k, int64) * int(st_obj%n_heads, int64) + &
              4_int64 * int(st_obj%d_conv, int64) * int(st_obj%d_conv_ch, int64)
  end function ft_deltanet_state_bytes

  !> Exact causal short depthwise 1D convolution step with optional bias & SiLU.
  !> conv_buf(1..K, c) stores oldest-to-newest window; w(1..K, c) matches order.
  pure subroutine ft_conv1d_causal_step(y, x, conv_buf, w, d_conv, d_ch, apply_silu, bias)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:), w(:, :)
    real(real32), contiguous, intent(inout) :: conv_buf(:, :)
    integer, intent(in) :: d_conv, d_ch
    logical, intent(in) :: apply_silu
    real(real32), contiguous, intent(in), optional :: bias(:)
    integer :: c, m
    real(real64) :: acc
    real(real32) :: v

    if (d_conv <= 0 .or. d_ch <= 0) return
    do c = 1, d_ch
      do m = 1, d_conv - 1
        conv_buf(m, c) = conv_buf(m + 1, c)
      end do
      conv_buf(d_conv, c) = x(c)
      acc = 0.0_real64
      do m = 1, d_conv
        acc = acc + real(conv_buf(m, c) * w(m, c), real64)
      end do
      if (present(bias)) acc = acc + real(bias(c), real64)
      v = real(acc, real32)
      if (apply_silu) then
        if (v < -88.0_real32) then
          y(c) = 0.0_real32
        else if (v > 88.0_real32) then
          y(c) = v
        else
          y(c) = v / (1.0_real32 + exp(-v))
        end if
      else
        y(c) = v
      end if
    end do
  end subroutine ft_conv1d_causal_step

  !> Per-head L2 normalization in real64 (used on Q and K in Gated DeltaNet).
  pure subroutine ft_l2_norm_heads_ref(vec, n_heads, d_h, eps)
    real(real32), contiguous, intent(inout) :: vec(:)
    integer, intent(in) :: n_heads, d_h
    real(real32), intent(in) :: eps
    integer :: h, i, base
    real(real64) :: ss
    real(real32) :: inv_n

    if (n_heads <= 0 .or. d_h <= 0) return
    do h = 1, n_heads
      base = (h - 1) * d_h
      ss = 0.0_real64
      do i = 1, d_h
        ss = ss + real(vec(base + i) * vec(base + i), real64)
      end do
      inv_n = 1.0_real32 / sqrt(real(ss, real32) + max(eps, tiny(1.0_real32)))
      do i = 1, d_h
        vec(base + i) = vec(base + i) * inv_n
      end do
    end do
  end subroutine ft_l2_norm_heads_ref

  !> Reference Gated DeltaNet single-token recurrent update (real64 accumulation,
  !> explicit loops, zero matmul/dot_product/sum intrinsics).
  !> alpha(h) in [0, 1] is the per-head decay gate; beta(h) in [0, 1] is write rate.
  pure subroutine ft_deltanet_step_ref(out_v, s_state, q, k, v, alpha, beta, &
                                       n_heads, d_k, d_v)
    real(real32), contiguous, intent(out) :: out_v(:)
    real(real32), contiguous, intent(inout) :: s_state(:, :, :)
    real(real32), contiguous, intent(in) :: q(:), k(:), v(:), alpha(:), beta(:)
    integer, intent(in) :: n_heads, d_k, d_v
    integer :: h, i, j, q_off, v_off
    real(real64) :: ah, bh, pred, delta_i, acc, prod, s_new

    if (n_heads <= 0 .or. d_k <= 0 .or. d_v <= 0) return
    do h = 1, n_heads
      q_off = (h - 1) * d_k
      v_off = (h - 1) * d_v
      ah = real(alpha(h), real64)
      bh = real(beta(h), real64)
      if (.not. (abs(ah) <= huge(1.0_real64))) ah = 0.0_real64
      if (.not. (abs(bh) <= huge(1.0_real64))) bh = 0.0_real64

      ! 1. Predict v_pred(i) = sum_j (ah * S(i,j,h)) * k(j), then delta-update S(i,:,h)
      ! 2. Read out out_v(i) = sum_j S_new(i,j,h) * q(j)
      do i = 1, d_v
        pred = 0.0_real64
        do j = 1, d_k
          prod = (ah * real(s_state(i, j, h), real64)) * real(k(q_off + j), real64)
          pred = pred + prod
        end do
        delta_i = bh * (real(v(v_off + i), real64) - pred)
        acc = 0.0_real64
        do j = 1, d_k
          s_new = ah * real(s_state(i, j, h), real64) + delta_i * real(k(q_off + j), real64)
          s_state(i, j, h) = real(s_new, real32)
          acc = acc + real(s_state(i, j, h), real64) * real(q(q_off + j), real64)
        end do
        out_v(v_off + i) = real(acc, real32)
      end do
    end do
  end subroutine ft_deltanet_step_ref

  !> Head-parallel standard Fortran 2018 do concurrent Gated DeltaNet step.
  !> Each head h owns an independent slice s_state(:, :, h) and output block
  !> out_v((h-1)*d_v + 1 : h*d_v), guaranteeing T0 bit-identity across thread counts.
  pure subroutine ft_deltanet_step_dc(out_v, s_state, q, k, v, alpha, beta, &
                                      n_heads, d_k, d_v)
    real(real32), contiguous, intent(out) :: out_v(:)
    real(real32), contiguous, intent(inout) :: s_state(:, :, :)
    real(real32), contiguous, intent(in) :: q(:), k(:), v(:), alpha(:), beta(:)
    integer, intent(in) :: n_heads, d_k, d_v
    integer :: h, i, j, q_off, v_off
    real(real64) :: ah, bh, pred, delta_i, acc, s_new

    if (n_heads <= 0 .or. d_k <= 0 .or. d_v <= 0) return
    do concurrent (h = 1:n_heads) default(none) &
        shared(out_v, s_state, q, k, v, alpha, beta, d_k, d_v) &
        local(q_off, v_off, ah, bh, i, j, pred, delta_i, acc, s_new)
      q_off = (h - 1) * d_k
      v_off = (h - 1) * d_v
      ah = real(alpha(h), real64)
      bh = real(beta(h), real64)
      if (.not. (abs(ah) <= huge(1.0_real64))) ah = 0.0_real64
      if (.not. (abs(bh) <= huge(1.0_real64))) bh = 0.0_real64

      do i = 1, d_v
        pred = 0.0_real64
        do j = 1, d_k
          pred = pred + (ah * real(s_state(i, j, h), real64)) * real(k(q_off + j), real64)
        end do
        delta_i = bh * (real(v(v_off + i), real64) - pred)
        acc = 0.0_real64
        do j = 1, d_k
          s_new = ah * real(s_state(i, j, h), real64) + delta_i * real(k(q_off + j), real64)
          s_state(i, j, h) = real(s_new, real32)
          acc = acc + real(s_state(i, j, h), real64) * real(q(q_off + j), real64)
        end do
        out_v(v_off + i) = real(acc, real32)
      end do
    end do
  end subroutine ft_deltanet_step_dc

  !> Multi-token causal Gated DeltaNet sequence evaluation (T tokens).
  !> Guaranteed bit-identical to T sequential calls to ft_deltanet_step_ref.
  pure subroutine ft_deltanet_chunk_ref(out_seq, s_state, q_seq, k_seq, v_seq, &
                                        alpha_seq, beta_seq, n_tok, n_heads, d_k, d_v)
    real(real32), contiguous, intent(out) :: out_seq(:, :)
    real(real32), contiguous, intent(inout) :: s_state(:, :, :)
    real(real32), contiguous, intent(in) :: q_seq(:, :), k_seq(:, :), v_seq(:, :)
    real(real32), contiguous, intent(in) :: alpha_seq(:, :), beta_seq(:, :)
    integer, intent(in) :: n_tok, n_heads, d_k, d_v
    integer :: t

    do t = 1, n_tok
      call ft_deltanet_step_ref(out_seq(:, t), s_state, q_seq(:, t), k_seq(:, t), &
                                v_seq(:, t), alpha_seq(:, t), beta_seq(:, t), &
                                n_heads, d_k, d_v)
    end do
  end subroutine ft_deltanet_chunk_ref

  !> As ft_deltanet_chunk_ref, bit for bit. Heads run in parallel, and each takes
  !> its rows in vectors: rows never mix, so no sum is reordered.
  pure subroutine ft_deltanet_chunk_dc(out_seq, s_state, q_seq, k_seq, v_seq, &
                                       alpha_seq, beta_seq, n_tok, n_heads, d_k, d_v)
    real(real32), contiguous, intent(out) :: out_seq(:, :)
    real(real32), contiguous, intent(inout) :: s_state(:, :, :)
    real(real32), contiguous, intent(in) :: q_seq(:, :), k_seq(:, :), v_seq(:, :)
    real(real32), contiguous, intent(in) :: alpha_seq(:, :), beta_seq(:, :)
    integer, intent(in) :: n_tok, n_heads, d_k, d_v
    integer :: h, i, j, t, base, n, q_off, v_off
    real(real64) :: ah, bh, x, pred(VALUE_LANES), step(VALUE_LANES), acc(VALUE_LANES)

    if (n_tok <= 0 .or. n_heads <= 0 .or. d_k <= 0 .or. d_v <= 0) return
    do concurrent (h = 1:n_heads) default(none) &
        shared(out_seq, s_state, q_seq, k_seq, v_seq, alpha_seq, beta_seq, n_tok, d_k, d_v) &
        local(q_off, v_off, ah, bh, i, j, t, base, n, x, pred, step, acc)
      q_off = (h - 1) * d_k
      v_off = (h - 1) * d_v
      do base = 0, d_v - 1, VALUE_LANES
        n = min(VALUE_LANES, d_v - base)
        do t = 1, n_tok
          ah = real(alpha_seq(h, t), real64)
          bh = real(beta_seq(h, t), real64)
          if (.not. (abs(ah) <= huge(1.0_real64))) ah = 0.0_real64
          if (.not. (abs(bh) <= huge(1.0_real64))) bh = 0.0_real64
          do i = 1, n
            pred(i) = 0.0_real64
            acc(i) = 0.0_real64
          end do
          do j = 1, d_k
            x = real(k_seq(q_off + j, t), real64)
            do i = 1, n
              pred(i) = pred(i) + (ah * real(s_state(base + i, j, h), real64)) * x
            end do
          end do
          do i = 1, n
            step(i) = bh * (real(v_seq(v_off + base + i, t), real64) - pred(i))
          end do
          do j = 1, d_k
            x = real(k_seq(q_off + j, t), real64)
            do i = 1, n
              s_state(base + i, j, h) = real(ah * real(s_state(base + i, j, h), real64) + step(i) * x, real32)
              acc(i) = acc(i) + real(s_state(base + i, j, h), real64) * real(q_seq(q_off + j, t), real64)
            end do
          end do
          do i = 1, n
            out_seq(v_off + base + i, t) = real(acc(i), real32)
          end do
        end do
      end do
    end do
  end subroutine ft_deltanet_chunk_dc

  !> Bytes ft_delta_work_init allocates.
  pure integer(int64) function ft_delta_work_bytes(shape, tokens) result(n)
    type(ft_delta_shape_t), intent(in) :: shape
    integer, intent(in) :: tokens
    integer(int64) :: channels, values

    values = int(shape%d, int64) * int(shape%heads, int64)
    channels = 2_int64 * int(shape%d, int64) * int(shape%key_heads, int64) + values
    n = int(tokens, int64) * (2_int64 * channels + 5_int64 * values + 2_int64 * int(shape%heads, int64))
    n = 4_int64 * (n + channels * int(shape%kernel, int64))
  end function ft_delta_work_bytes

  subroutine ft_delta_work_init(work, shape, tokens, status)
    type(ft_delta_work_t), intent(out) :: work
    type(ft_delta_shape_t), intent(in) :: shape
    integer, intent(in) :: tokens
    type(ft_status_t), intent(out) :: status
    integer :: channels, values, astat

    values = shape%d * shape%heads
    channels = 2 * shape%d * shape%key_heads + values
    allocate (work%qkv(channels, tokens), work%z(values, tokens), work%alpha(shape%heads, tokens), &
              work%beta(shape%heads, tokens), work%y(values, tokens), work%past(channels, shape%kernel - 1 + tokens), &
              work%act(channels), work%q(values, tokens), work%k(values, tokens), work%v(values, tokens), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for linear attention scratch")
      return
    end if
    work%tokens = tokens
    status = ft_status_ok()
  end subroutine ft_delta_work_init

  !> Logistic function. With portable set it uses no library call, so the bits do
  !> not depend on the compiler.
  pure real(real32) function ft_sigmoid(x, portable) result(y)
    real(real32), intent(in) :: x
    logical, intent(in) :: portable

    if (x < -87.0_real32) then
      y = exp32(x, portable) ! 1 + exp(-x) would overflow
    else
      y = 1.0_real32 / (1.0_real32 + exp32(-x, portable))
    end if
  end function ft_sigmoid

  !> exp for x at most 87.
  pure real(real32) function exp32(x, portable) result(y)
    real(real32), intent(in) :: x
    logical, intent(in) :: portable

    if (x < -87.0_real32) then
      y = 0.0_real32
    else if (portable) then
      y = ft_exp_portable(x)
    else
      y = real(exp(real(x, real64)), real32)
    end if
  end function exp32

  !> log(1 + exp(x)) without overflow, and with small results kept exact.
  pure real(real32) function softplus(x, portable) result(y)
    real(real32), intent(in) :: x
    logical, intent(in) :: portable
    real(real64) :: e, u, l

    if (x > 20.0_real32) then
      y = x
      return
    end if
    e = real(exp32(x, portable), real64)
    u = 1.0_real64 + e
    if (u <= 1.0_real64) then
      y = real(e, real32)
      return
    end if
    if (portable) then
      l = ft_ln_portable(u)
    else
      l = log(u)
    end if
    y = real(l * (e / (u - 1.0_real64)), real32)
  end function softplus

  !> Linear attention with a gated delta rule over the first nb tokens of work.
  !> From llama.cpp b13043, build_layer_attn_linear in qwen35.cpp:
  !>   [q, k, v] = silu(conv(qkv)), with q and k scaled to length one per head
  !>   decay = exp(a * softplus(alpha + dt)),  rate = sigmoid(beta)
  !>   S = decay S,  S = S + rate (v - S k) k',  y = S q / sqrt(d)
  !>   y = rmsnorm(y) * silu(z)
  !> hist holds the last kernel - 1 columns of qkv, oldest first. conv has the
  !> channel first. Key heads repeat in turn over the value heads.
  subroutine ft_delta_mix(work, nb, state, hist, conv, a, dt, norm, eps, shape, fast, portable)
    type(ft_delta_work_t), intent(inout) :: work
    integer, intent(in) :: nb
    real(real32), contiguous, intent(inout) :: state(:, :, :), hist(:, :)
    real(real32), contiguous, intent(in) :: conv(:, :), a(:), dt(:), norm(:)
    real(real32), intent(in) :: eps
    type(ft_delta_shape_t), intent(in) :: shape
    logical, intent(in) :: fast, portable
    integer :: channels, keys, d, t, m, c, h, src, dst
    real(real32) :: scale, acc

    d = shape%d
    keys = d * shape%key_heads
    channels = 2 * keys + d * shape%heads
    scale = 1.0_real32 / sqrt(real(d, real32))
    do m = 1, shape%kernel - 1
      work%past(:, m) = hist(:, m)
    end do
    do t = 1, nb
      work%past(:, shape%kernel - 1 + t) = work%qkv(:, t)
    end do
    do m = 1, shape%kernel - 1
      hist(:, m) = work%past(:, nb + m)
    end do

    do t = 1, nb
      do c = 1, channels
        acc = 0.0_real32
        do m = 1, shape%kernel
          acc = acc + work%past(c, t + m - 1) * conv(c, m)
        end do
        work%act(c) = acc
      end do
      call silu(work%act, channels, portable)
      call ft_l2_norm_heads_ref(work%act(1:2 * keys), 2 * shape%key_heads, d, eps)
      do h = 1, shape%heads
        dst = (h - 1) * d
        src = mod(h - 1, shape%key_heads) * d
        do c = 1, d
          work%q(dst + c, t) = work%act(src + c) * scale
          work%k(dst + c, t) = work%act(keys + src + c)
          work%v(dst + c, t) = work%act(2 * keys + dst + c)
        end do
        work%alpha(h, t) = exp32(a(h) * softplus(work%alpha(h, t) + dt(h), portable), portable)
        work%beta(h, t) = ft_sigmoid(work%beta(h, t), portable)
      end do
    end do

    if (fast) then
      call ft_deltanet_chunk_dc(work%y, state, work%q, work%k, work%v, work%alpha, work%beta, nb, shape%heads, d, d)
    else
      call ft_deltanet_chunk_ref(work%y, state, work%q, work%k, work%v, work%alpha, work%beta, nb, shape%heads, d, d)
    end if

    do t = 1, nb
      call silu(work%z(:, t), d * shape%heads, portable)
      do h = 1, shape%heads
        dst = (h - 1) * d
        call ft_rmsnorm_f32_ref(work%act(1:d), work%y(dst + 1:dst + d, t), norm, eps)
        do c = 1, d
          work%y(dst + c, t) = work%act(c) * work%z(dst + c, t)
        end do
      end do
    end do
  end subroutine ft_delta_mix

  pure subroutine silu(x, n, portable)
    real(real32), contiguous, intent(inout) :: x(:)
    integer, intent(in) :: n
    logical, intent(in) :: portable
    real(real32) :: part(256)
    integer :: i, first, m

    do first = 0, n - 1, size(part)
      m = min(size(part), n - first)
      if (portable) then
        do i = 1, m
          part(i) = ft_silu_portable(x(first + i))
        end do
      else
        call ft_silu_f32_ref(part, x(first + 1:first + m), m)
      end if
      do i = 1, m
        x(first + i) = part(i)
      end do
    end do
  end subroutine silu

end module ft_deltanet
