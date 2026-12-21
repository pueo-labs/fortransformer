!> Reference kernels for the text path of the qwen4exp architecture.
!>
!> Every procedure names the function it follows at llama.cpp commit
!> 6606b17dd38199a6320ea788536ab14007ebe60c. Short file names below mean
!> src/models/qwen4exp.cpp (qwen4exp), src/models/delta-net-base.cpp,
!> src/llama-graph.cpp, src/llama-memory-hybrid-idx.cpp and
!> ggml/src/ggml-cpu/ops.cpp (ops).
!>
!> These are isolated kernels. No loader or forward pass calls them and the
!> engine still reports UNSUPPORTED for qwen4exp. Weights are binary32. The
!> pinned CPU backend also rounds the activations entering a BF16 matrix to
!> BF16, which is not modeled here.
!>
!> Matrices follow the GGUF order, W(n_in, n_out). A cache belongs to one text
!> sequence. Shapes are checked and bounded, and activations must be finite,
!> before any state changes. Weights are trusted to be finite.
module ft_qwen4_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_kernels_ref, only: ft_dot_f32_ref, ft_matvec_f32_ref, ft_rmsnorm_f32_ref, &
                            ft_silu_f32_ref, ft_swiglu_f32_ref, ft_softmax_f32_ref, &
                            ft_rope_apply_neox_ref
  implicit none
  private

  public :: ft_qwen4_hc_t, ft_qwen4_ple_t, ft_qwen4_linear_t, ft_qwen4_qsa_t, ft_qwen4_moe_t
  public :: ft_qwen4_linear_state_t, ft_qwen4_qsa_state_t
  public :: ft_qwen4_rope_table_ref, ft_qwen4_conv_ref
  public :: ft_qwen4_hc_mix_ref, ft_qwen4_hc_combine_ref
  public :: ft_qwen4_ple_gate_ref, ft_qwen4_ple_ref
  public :: ft_qwen4_delta_step_ref, ft_qwen4_linear_init, ft_qwen4_linear_reset, ft_qwen4_linear_ref
  public :: ft_qwen4_select_ref, ft_qwen4_qsa_init, ft_qwen4_qsa_reset, ft_qwen4_qsa_ref
  public :: ft_qwen4_top_ref, ft_qwen4_moe_ref

  !> Largest number of elements in any one array.
  integer(int64), parameter :: MAX_ELEMENTS = 268435456_int64
  integer(int32), parameter :: NEG_INF_BITS = -8388608_int32

  !> Low-rank mixer over hc residual streams. With has_inject the down matrix
  !> carries hc more output rows, the packed hc_*_down_inject tensor.
  type :: ft_qwen4_hc_t
    integer :: n_embd = 0, hc = 0, low_rank = 0
    logical :: has_inject = .true.
    real(real32) :: eps = 0.0_real32
    real(real32), allocatable :: norm(:, :), down(:, :), up(:, :)
  end type ft_qwen4_hc_t

  !> Per-layer n-gram embedding block. The dilation is the n-gram size.
  type :: ft_qwen4_ple_t
    integer :: n_embd = 0, hc = 0, kernel = 0, dilation = 0
    real(real32) :: eps = 0.0_real32
    real(real32), allocatable :: key(:, :), value(:, :), conv(:, :)
    real(real32), allocatable :: norm_key(:, :), norm_query(:, :), norm_conv(:, :)
  end type ft_qwen4_ple_t

  !> Recurrent linear-attention block. qkvz holds q, k, v and the output gate.
  type :: ft_qwen4_linear_t
    integer :: n_embd = 0, d_head = 0, n_key = 0, n_value = 0, kernel = 0
    real(real32) :: eps = 0.0_real32
    real(real32), allocatable :: qkvz(:, :), conv(:, :), beta_alpha(:, :), out(:, :)
    real(real32), allocatable :: a(:), dt(:), norm(:)
  end type ft_qwen4_linear_t

  !> hist(kernel-1, channels) is oldest first. s(i, j, h) has the key index i
  !> contiguous, the transposed storage of ggml_gated_delta_net.
  type :: ft_qwen4_linear_state_t
    real(real32), allocatable :: hist(:, :), s(:, :, :)
  end type ft_qwen4_linear_state_t

  !> Sparse full-attention block. q interleaves [query | gate] per head.
  type :: ft_qwen4_qsa_t
    integer :: n_embd = 0, n_head = 0, n_kv = 0, d_head = 0
    integer :: n_index = 0, d_index = 0, pool = 0, budget = 0
    integer :: n_rot = 0, sections(4) = 0
    real(real32) :: freq_base = 0.0_real32, eps = 0.0_real32
    real(real32), allocatable :: q(:, :), k(:, :), v(:, :), out(:, :), q_norm(:), k_norm(:)
    real(real32), allocatable :: index_q(:, :), index_k(:, :), index_q_norm(:), index_k_norm(:)
  end type ft_qwen4_qsa_t

  !> Cells are stored in sequence order. Only cells 1..n are live.
  type :: ft_qwen4_qsa_state_t
    integer :: n = 0, capacity = 0
    integer(int32), allocatable :: pos(:)
    real(real32), allocatable :: k(:, :, :), v(:, :, :), index_key(:, :), pooled(:, :)
  end type ft_qwen4_qsa_state_t

  !> Routed experts and the sigmoid-gated shared expert.
  type :: ft_qwen4_moe_t
    integer :: n_embd = 0, n_expert = 0, n_used = 0, n_ff = 0, n_ff_shared = 0
    real(real32), allocatable :: router(:, :), gate(:, :, :), up(:, :, :), down(:, :, :)
    real(real32), allocatable :: shared_gate(:, :), shared_up(:, :), shared_down(:, :), shared_router(:)
  end type ft_qwen4_moe_t

contains

  !> True when all extents are positive and their product is bounded.
  pure logical function fits(n)
    integer, intent(in) :: n(:)
    integer(int64) :: p
    integer :: i
    fits = .false.
    p = 1
    do i = 1, size(n)
      if (n(i) < 1) return
      if (p > MAX_ELEMENTS / int(n(i), int64)) return
      p = p * int(n(i), int64)
    end do
    fits = .true.
  end function fits

  pure logical function is1(a, n)
    real(real32), allocatable, intent(in) :: a(:)
    integer, intent(in) :: n
    is1 = allocated(a)
    if (is1) is1 = size(a) == n
  end function is1

  pure logical function is2(a, n1, n2)
    real(real32), allocatable, intent(in) :: a(:, :)
    integer, intent(in) :: n1, n2
    is2 = allocated(a)
    if (is2) is2 = size(a, 1) == n1 .and. size(a, 2) == n2
  end function is2

  pure logical function is3(a, n1, n2, n3)
    real(real32), allocatable, intent(in) :: a(:, :, :)
    integer, intent(in) :: n1, n2, n3
    is3 = allocated(a)
    if (is3) is3 = size(a, 1) == n1 .and. size(a, 2) == n2 .and. size(a, 3) == n3
  end function is3

  pure logical function positive(x)
    real(real32), intent(in) :: x
    positive = ieee_is_finite(x)
    if (positive) positive = x > 0.0_real32
  end function positive

  !> expf rounded from binary64. Callers keep x below the binary32 overflow.
  pure real(real32) function expf(x)
    real(real32), intent(in) :: x
    if (x < -104.0_real32) then
      expf = 0.0_real32
    else
      expf = real(exp(real(x, real64)), real32)
    end if
  end function expf

  !> op_sigmoid in ggml-cpu/unary-ops.cpp.
  pure real(real32) function sigmoid(x)
    real(real32), intent(in) :: x
    if (x < -88.0_real32) then
      ! expf(-x) nears overflow. The result is below 1e-38.
      sigmoid = expf(x)
    else
      sigmoid = 1.0_real32 / (1.0_real32 + expf(-x))
    end if
  end function sigmoid

  !> op_softplus in ggml-cpu/unary-ops.cpp: log1p(exp(x)), x above 20.
  !> The quotient restores what is lost when 1 + e rounds.
  pure real(real32) function softplus(x)
    real(real32), intent(in) :: x
    real(real64) :: e, u
    if (x > 20.0_real32) then
      softplus = x
      return
    end if
    e = real(expf(x), real64)
    u = 1.0_real64 + e
    if (u <= 1.0_real64) then
      softplus = real(e, real32)
    else
      softplus = real(log(u) * (e / (u - 1.0_real64)), real32)
    end if
  end function softplus

  !> One position of interleaved M-RoPE. Follows ggml_mrope_cache_init (ops)
  !> with is_imrope, frequency scale 1 and no YaRN. Positions are t, y, x and
  !> an extra axis. llama_batch expands a text position p to [p, p, p, 0].
  !> Sections must cover exactly n_rot/2 pairs, as in the pinned model.
  pure subroutine ft_qwen4_rope_table_ref(cs, sn, pos, sections, n_rot, freq_base, status)
    real(real32), contiguous, intent(out) :: cs(:), sn(:)
    integer(int32), intent(in) :: pos(4)
    integer, intent(in) :: sections(4), n_rot
    real(real32), intent(in) :: freq_base
    type(ft_status_t), intent(out) :: status
    real(real32) :: theta(4), scale
    integer :: j, axis

    if (.not. rope_ok(sections, n_rot, freq_base) .or. any(pos < 0) .or. &
        size(cs) /= n_rot / 2 .or. size(sn) /= n_rot / 2) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid Qwen4 rotary shape or position")
      return
    end if
    theta = real(pos, real32)
    scale = freq_base ** (-2.0_real32 / real(n_rot, real32))
    do j = 0, n_rot / 2 - 1
      axis = 4
      if (mod(j, 3) == 0 .and. j < 3 * sections(1)) axis = 1
      if (mod(j, 3) == 1 .and. j < 3 * sections(2)) axis = 2
      if (mod(j, 3) == 2 .and. j < 3 * sections(3)) axis = 3
      cs(j + 1) = cos(theta(axis))
      sn(j + 1) = sin(theta(axis))
      theta = theta * scale
    end do
    status = ft_status_ok()
  end subroutine ft_qwen4_rope_table_ref

  pure logical function rope_ok(sections, n_rot, freq_base)
    integer, intent(in) :: sections(4), n_rot
    real(real32), intent(in) :: freq_base
    rope_ok = .false.
    if (n_rot < 2 .or. n_rot > 65536 .or. .not. positive(freq_base)) return
    if (mod(n_rot, 2) /= 0 .or. any(sections < 0) .or. any(sections > n_rot / 2)) return
    rope_ok = sections(1) + sections(2) + sections(3) + sections(4) == n_rot / 2
  end function rope_ok

  !> Stateful causal depthwise convolution over a chunk, without bias.
  !>   y(c,t) = sum_k w(k,c) * x(c, t - (K-k)*dilation),  k = 1..K
  !> hist((K-1)*dilation, channels) is oldest first, zero at sequence start,
  !> and becomes the newest inputs on return. Follows build_conv_state_at with
  !> ggml_compute_forward_ssm_conv_f32 (ops, binary32 sum) or, when wide, the
  !> dilated im2col and mul_mat in build_ple (qwen4exp, binary64 sum).
  pure subroutine ft_qwen4_conv_ref(y, hist, x, w, dilation, wide, status)
    real(real32), contiguous, intent(out) :: y(:, :)
    real(real32), contiguous, intent(inout) :: hist(:, :)
    real(real32), contiguous, intent(in) :: x(:, :), w(:, :)
    integer, intent(in) :: dilation
    logical, intent(in) :: wide
    type(ft_status_t), intent(out) :: status
    integer :: channels, kernel, n_tok, n_hist, c, t, k, i
    real(real32) :: term, acc
    real(real64) :: acc64
    logical :: ok

    channels = size(x, 1)
    n_tok = size(x, 2)
    kernel = size(w, 1)
    ok = fits([channels, n_tok]) .and. fits([kernel, channels]) .and. fits([kernel, dilation])
    if (ok) ok = size(w, 2) == channels .and. size(hist, 1) == (kernel - 1) * dilation .and. &
      size(hist, 2) == channels .and. size(y, 1) == channels .and. size(y, 2) == n_tok
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 convolution shapes do not agree")
      return
    end if
    n_hist = (kernel - 1) * dilation
    do t = 1, n_tok
      do c = 1, channels
        acc = 0.0_real32
        acc64 = 0.0_real64
        do k = 1, kernel
          term = w(k, c) * at(t - (kernel - k) * dilation, c)
          if (wide) then
            acc64 = acc64 + real(term, real64)
          else
            acc = acc + term
          end if
        end do
        if (wide) acc = real(acc64, real32)
        y(c, t) = acc
      end do
    end do
    ! Ascending order never overwrites an entry that is still to be read.
    do c = 1, channels
      do i = 1, n_hist
        hist(i, c) = at(n_tok - n_hist + i, c)
      end do
    end do
    status = ft_status_ok()
  contains
    pure real(real32) function at(j, ch)
      integer, intent(in) :: j, ch
      if (j >= 1) then
        at = x(ch, j)
      else
        at = hist(n_hist + j, ch)
      end if
    end function at
  end subroutine ft_qwen4_conv_ref

  !> Mix the streams of one token. Follows graph::build_hc_mix (qwen4exp),
  !> the unfused branch.
  !>   n_s = rmsnorm(x_s) * norm_s,  [lo, inject] = down^T n / hc
  !>   mixed = (sum_s n_s * sigmoid(up^T silu(lo))_s) / hc
  !> The final output mixer has no inject rows. Pass a zero-sized inject.
  pure subroutine ft_qwen4_hc_mix_ref(mixed, inject, x, w, status)
    real(real32), contiguous, intent(out) :: mixed(:), inject(:)
    real(real32), contiguous, intent(in) :: x(:, :)
    type(ft_qwen4_hc_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: flat(:), lo(:), act(:), gate(:)
    real(real32) :: scale, acc
    integer :: width, n_inj, i, s, base, astat
    logical :: ok

    n_inj = 0
    if (w%has_inject) n_inj = w%hc
    ok = fits([w%n_embd, w%hc]) .and. w%hc > 1 .and. positive(w%eps)
    if (ok) ok = fits([w%n_embd * w%hc, w%low_rank]) .and. fits([w%n_embd * w%hc, w%hc])
    if (ok) then
      width = w%n_embd * w%hc
      ok = is2(w%norm, w%n_embd, w%hc) .and. is2(w%down, width, w%low_rank + n_inj) .and. &
        is2(w%up, w%low_rank, width) .and. size(x, 1) == w%n_embd .and. size(x, 2) == w%hc .and. &
        size(mixed) == w%n_embd .and. size(inject) == n_inj
    end if
    if (ok) ok = all(ieee_is_finite(x))
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 residual mixer shapes or values are invalid")
      return
    end if
    allocate (flat(width), gate(width), lo(w%low_rank + n_inj), act(w%low_rank), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 residual mixer")
      return
    end if
    scale = 1.0_real32 / real(w%hc, real32)
    call grouped_norm(flat, x, w%norm, w%eps)
    call ft_matvec_f32_ref(lo, w%down, flat)
    do i = 1, size(lo)
      lo(i) = lo(i) * scale
    end do
    do i = 1, n_inj
      inject(i) = lo(w%low_rank + i)
    end do
    call ft_silu_f32_ref(act, lo, w%low_rank)
    call ft_matvec_f32_ref(gate, w%up, act)
    do i = 1, w%n_embd
      acc = flat(i) * sigmoid(gate(i))
      do s = 2, w%hc
        base = (s - 1) * w%n_embd
        acc = acc + flat(base + i) * sigmoid(gate(base + i))
      end do
      mixed(i) = acc * scale
    end do
    status = ft_status_ok()
  end subroutine ft_qwen4_hc_mix_ref

  !> RMS norm over each stream, times its gamma, flattened stream by stream.
  pure subroutine grouped_norm(flat, x, gamma, eps)
    real(real32), contiguous, intent(out) :: flat(:)
    real(real32), contiguous, intent(in) :: x(:, :), gamma(:, :)
    real(real32), intent(in) :: eps
    integer :: s, d
    d = size(x, 1)
    do s = 1, size(x, 2)
      call ft_rmsnorm_f32_ref(flat((s - 1) * d + 1:s * d), x(:, s), gamma(:, s), eps)
    end do
  end subroutine grouped_norm

  !> Add one block output to every stream: x_s = x_s + block * 2*sigmoid(inject_s).
  !> Follows graph::build_hc_combine (qwen4exp).
  pure subroutine ft_qwen4_hc_combine_ref(x, block, inject, status)
    real(real32), contiguous, intent(inout) :: x(:, :)
    real(real32), contiguous, intent(in) :: block(:), inject(:)
    type(ft_status_t), intent(out) :: status
    real(real32) :: weight
    integer :: i, s

    if (size(block) /= size(x, 1) .or. size(inject) /= size(x, 2) .or. size(x) == 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 residual combine shapes do not agree")
      return
    end if
    do s = 1, size(x, 2)
      weight = sigmoid(inject(s)) * 2.0_real32
      do i = 1, size(x, 1)
        x(i, s) = x(i, s) + block(i) * weight
      end do
    end do
    status = ft_status_ok()
  end subroutine ft_qwen4_hc_combine_ref

  !> sigmoid(sgn(s) * sqrt(max(|s|, 1e-6))) from graph::build_ple (qwen4exp).
  !> sgn(0) is 0, so the gate is 1/2 at 0 and steps by about 2.5e-4 beside it.
  pure real(real32) function ft_qwen4_ple_gate_ref(s) result(gate)
    real(real32), intent(in) :: s
    real(real32) :: mag
    mag = sqrt(max(abs(s), 1.0e-6_real32))
    if (s > 0.0_real32) then
      gate = sigmoid(mag)
    else if (s < 0.0_real32) then
      gate = sigmoid(-mag)
    else
      gate = 0.5_real32
    end if
  end function ft_qwen4_ple_gate_ref

  !> Add the per-layer embedding of a chunk to the residual streams.
  !> Follows graph::build_ple (qwen4exp). emb(:, t) is the concatenation of the
  !> gathered table rows in head order. hist is the cache of the dilated
  !> convolution, ((kernel-1)*dilation, n_embd*hc), zero at sequence start.
  !>   g_s = gate(norm(key^T e)_s . norm(x)_s / sqrt(n_embd))
  !>   u_s = g_s * value^T e,   x_s = x_s + (u_s + silu(conv(norm(u)))_s)
  pure subroutine ft_qwen4_ple_ref(x, hist, emb, w, status)
    real(real32), contiguous, intent(inout) :: x(:, :, :), hist(:, :)
    real(real32), contiguous, intent(in) :: emb(:, :)
    type(ft_qwen4_ple_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: key(:, :), query(:), flat(:), val(:), gated(:, :, :)
    real(real32), allocatable :: normed(:, :), conv(:, :), act(:)
    real(real32) :: scale, gate
    integer :: width, n_tok, t, s, i, base, astat
    logical :: ok

    n_tok = size(emb, 2)
    ok = fits([w%n_embd, w%hc, n_tok]) .and. fits([w%n_embd, w%n_embd, w%hc]) .and. &
      fits([w%kernel, w%dilation, w%n_embd, w%hc]) .and. positive(w%eps)
    if (ok) then
      width = w%n_embd * w%hc
      ok = is2(w%key, w%n_embd, width) .and. is2(w%value, w%n_embd, w%n_embd) .and. &
        is2(w%conv, w%kernel, width) .and. is2(w%norm_key, w%n_embd, w%hc) .and. &
        is2(w%norm_query, w%n_embd, w%hc) .and. is2(w%norm_conv, w%n_embd, w%hc) .and. &
        size(emb, 1) == w%n_embd .and. size(x, 1) == w%n_embd .and. size(x, 2) == w%hc .and. &
        size(x, 3) == n_tok .and. size(hist, 1) == (w%kernel - 1) * w%dilation .and. size(hist, 2) == width
    end if
    if (ok) ok = all(ieee_is_finite(x)) .and. all(ieee_is_finite(emb))
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 per-layer embedding shapes or values are invalid")
      return
    end if
    allocate (key(w%n_embd, w%hc), query(width), flat(width), val(w%n_embd), &
              gated(w%n_embd, w%hc, n_tok), normed(width, n_tok), conv(width, n_tok), act(width), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 per-layer embedding")
      return
    end if
    scale = 1.0_real32 / sqrt(real(w%n_embd, real32))
    do t = 1, n_tok
      do s = 1, w%hc
        base = (s - 1) * w%n_embd
        call ft_matvec_f32_ref(key(:, s), w%key(:, base + 1:base + w%n_embd), emb(:, t))
      end do
      call grouped_norm(flat, key, w%norm_key, w%eps)
      call grouped_norm(query, x(:, :, t), w%norm_query, w%eps)
      call ft_matvec_f32_ref(val, w%value, emb(:, t))
      do s = 1, w%hc
        base = (s - 1) * w%n_embd
        gate = ft_qwen4_ple_gate_ref(scale * ft_dot_f32_ref(flat(base + 1:base + w%n_embd), &
                                                            query(base + 1:base + w%n_embd), w%n_embd))
        do i = 1, w%n_embd
          gated(i, s, t) = val(i) * gate
        end do
      end do
      call grouped_norm(normed(:, t), gated(:, :, t), w%norm_conv, w%eps)
    end do
    call ft_qwen4_conv_ref(conv, hist, normed, w%conv, w%dilation, .true., status)
    if (.not. ft_is_ok(status)) return
    do t = 1, n_tok
      call ft_silu_f32_ref(act, conv(:, t), width)
      do s = 1, w%hc
        base = (s - 1) * w%n_embd
        do i = 1, w%n_embd
          x(i, s, t) = x(i, s, t) + (gated(i, s, t) + act(base + i))
        end do
      end do
    end do
  end subroutine ft_qwen4_ple_ref

  !> One token of the gated delta rule for all value heads. Follows
  !> ggml_compute_forward_gated_delta_net_one_chunk (ops), scalar decay branch.
  !> With S_ij stored as s(i, j, h), key head m = mod(h-1, n_key) + 1:
  !>   S = exp(g_h) S;  e_j = beta_h (v_j - sum_i S_ij k_i);  S_ij = S_ij + k_i e_j
  !>   y_j = (sum_i S_ij q_i) / sqrt(d)
  !> Key heads repeat cyclically over value heads, unlike grouped attention.
  pure subroutine ft_qwen4_delta_step_ref(y, s, q, k, v, g, beta, status)
    real(real32), contiguous, intent(out) :: y(:, :)
    real(real32), contiguous, intent(inout) :: s(:, :, :)
    real(real32), contiguous, intent(in) :: q(:, :), k(:, :), v(:, :), g(:), beta(:)
    type(ft_status_t), intent(out) :: status
    real(real32) :: decay, err, scale
    integer :: d, h, m, i, j
    logical :: ok

    d = size(v, 1)
    ok = fits([d, d, size(v, 2)]) .and. fits([d, size(k, 2)])
    if (ok) ok = mod(size(v, 2), size(k, 2)) == 0 .and. all(shape(q) == shape(k)) .and. size(k, 1) == d .and. &
      all(shape(y) == shape(v)) .and. all(shape(s) == [d, d, size(v, 2)]) .and. &
      size(g) == size(v, 2) .and. size(beta) == size(v, 2)
    if (ok) ok = all(ieee_is_finite(g))
    if (ok) ok = all(g <= 88.0_real32)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid Qwen4 delta rule shape or decay")
      return
    end if
    scale = 1.0_real32 / sqrt(real(d, real32))
    do h = 1, size(v, 2)
      m = mod(h - 1, size(k, 2)) + 1
      decay = expf(g(h))
      do j = 1, d
        do i = 1, d
          s(i, j, h) = s(i, j, h) * decay
        end do
        err = (v(j, h) - ft_dot_f32_ref(s(:, j, h), k(:, m), d)) * beta(h)
        do i = 1, d
          s(i, j, h) = s(i, j, h) + k(i, m) * err
        end do
        y(j, h) = ft_dot_f32_ref(s(:, j, h), q(:, m), d) * scale
      end do
    end do
    status = ft_status_ok()
  end subroutine ft_qwen4_delta_step_ref

  pure logical function linear_ok(w)
    type(ft_qwen4_linear_t), intent(in) :: w
    integer :: nk, nv
    linear_ok = .false.
    if (.not. fits([2, w%d_head, w%n_key]) .or. .not. fits([2, w%d_head, w%n_value])) return
    if (.not. fits([w%d_head, w%d_head, w%n_value]) .or. mod(w%n_value, w%n_key) /= 0) return
    nk = 2 * w%d_head * w%n_key
    nv = w%d_head * w%n_value
    if (.not. fits([w%n_embd, nk + 2 * nv]) .or. .not. fits([w%kernel, nk + nv])) return
    if (.not. positive(w%eps)) return
    linear_ok = is2(w%qkvz, w%n_embd, nk + 2 * nv) .and. is2(w%conv, w%kernel, nk + nv) .and. &
      is2(w%beta_alpha, w%n_embd, 2 * w%n_value) .and. is2(w%out, nv, w%n_embd) .and. &
      is1(w%a, w%n_value) .and. is1(w%dt, w%n_value) .and. is1(w%norm, w%d_head)
  end function linear_ok

  pure subroutine ft_qwen4_linear_init(state, w, status)
    type(ft_qwen4_linear_state_t), intent(out) :: state
    type(ft_qwen4_linear_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    integer :: astat
    if (.not. linear_ok(w)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 linear attention shapes or values are invalid")
      return
    end if
    allocate (state%hist(w%kernel - 1, size(w%conv, 2)), state%s(w%d_head, w%d_head, w%n_value), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 recurrent state")
      return
    end if
    call ft_qwen4_linear_reset(state)
    status = ft_status_ok()
  end subroutine ft_qwen4_linear_init

  !> A new sequence starts from zero states, as build_rs does (llama-graph).
  pure subroutine ft_qwen4_linear_reset(state)
    type(ft_qwen4_linear_state_t), intent(inout) :: state
    if (allocated(state%hist)) state%hist = 0.0_real32
    if (allocated(state%s)) state%s = 0.0_real32
  end subroutine ft_qwen4_linear_reset

  !> Recurrent linear attention over a chunk. Follows build_layer_attn_linear,
  !> build_qkvz and build_norm_gated (qwen4exp) with build_gdn_l2_norm (models.h).
  !>   [q,k,v] = silu(conv(W x));  q, k = l2norm per head
  !>   [b, r] = B x;  beta = sigmoid(b);  g = a * softplus(r + dt)
  !>   y = out^T (rmsnorm(delta(q,k,v,g,beta)) * sigmoid(z))
  pure subroutine ft_qwen4_linear_ref(y, state, x, w, status)
    real(real32), contiguous, intent(out) :: y(:, :)
    type(ft_qwen4_linear_state_t), intent(inout) :: state
    real(real32), contiguous, intent(in) :: x(:, :)
    type(ft_qwen4_linear_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    real(real32), allocatable :: qkv(:, :), z(:), conv(:, :), act(:), q(:, :), k(:, :), v(:, :)
    real(real32), allocatable :: core(:, :), ba(:), g(:, :), beta(:, :), unit(:), flat(:)
    integer :: n_tok, d, nk, ch, t, h, i, base, astat
    logical :: ok

    n_tok = size(x, 2)
    ok = linear_ok(w)
    if (ok) then
      d = w%d_head
      nk = d * w%n_key
      ch = 2 * nk + d * w%n_value
      ok = fits([ch, n_tok]) .and. fits([w%n_embd, n_tok]) .and. size(x, 1) == w%n_embd .and. &
        all(shape(y) == shape(x)) .and. is2(state%hist, w%kernel - 1, ch) .and. is3(state%s, d, d, w%n_value)
    end if
    if (ok) ok = all(ieee_is_finite(x))
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 linear attention shapes or values are invalid")
      return
    end if
    allocate (qkv(ch, n_tok), conv(ch, n_tok), act(ch), z(d * w%n_value), q(d, w%n_key), k(d, w%n_key), &
              v(d, w%n_value), core(d, w%n_value), ba(2 * w%n_value), g(w%n_value, n_tok), &
              beta(w%n_value, n_tok), unit(d), flat(d * w%n_value), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 linear attention")
      return
    end if
    do t = 1, n_tok
      call ft_matvec_f32_ref(qkv(:, t), w%qkvz(:, 1:ch), x(:, t))
      call ft_matvec_f32_ref(ba, w%beta_alpha, x(:, t))
      do h = 1, w%n_value
        beta(h, t) = sigmoid(ba(h))
        g(h, t) = softplus(ba(w%n_value + h) + w%dt(h)) * w%a(h)
      end do
    end do
    ok = all(ieee_is_finite(g))
    if (ok) ok = all(g <= 88.0_real32)
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 decay exponent is out of range")
      return
    end if
    call ft_qwen4_conv_ref(conv, state%hist, qkv, w%conv, 1, .false., status)
    if (.not. ft_is_ok(status)) return
    ! build_gdn_l2_norm is an RMS norm with eps/d, then a factor 1/sqrt(d).
    unit = 1.0_real32 / sqrt(real(d, real32))
    do t = 1, n_tok
      call ft_silu_f32_ref(act, conv(:, t), ch)
      do h = 1, w%n_key
        base = (h - 1) * d
        call ft_rmsnorm_f32_ref(q(:, h), act(base + 1:base + d), unit, w%eps / real(d, real32))
        call ft_rmsnorm_f32_ref(k(:, h), act(nk + base + 1:nk + base + d), unit, w%eps / real(d, real32))
      end do
      do h = 1, w%n_value
        do i = 1, d
          v(i, h) = act(2 * nk + (h - 1) * d + i)
        end do
      end do
      call ft_qwen4_delta_step_ref(core, state%s, q, k, v, g(:, t), beta(:, t), status)
      if (.not. ft_is_ok(status)) return
      call ft_matvec_f32_ref(z, w%qkvz(:, ch + 1:), x(:, t))
      do h = 1, w%n_value
        base = (h - 1) * d
        call ft_rmsnorm_f32_ref(flat(base + 1:base + d), core(:, h), w%norm, w%eps)
        do i = base + 1, base + d
          flat(i) = flat(i) * sigmoid(z(i))
        end do
      end do
      call ft_matvec_f32_ref(y(:, t), w%out, flat)
    end do
  end subroutine ft_qwen4_linear_ref

  !> Indices of the size(idx) largest values, descending. An equal value keeps
  !> the lower index. The pinned std::sort and std::partial_sort (ops) leave
  !> the order of equal values unspecified, so this rule is a local choice.
  pure subroutine ft_qwen4_top_ref(idx, val, status)
    integer, contiguous, intent(out) :: idx(:)
    real(real32), contiguous, intent(in) :: val(:)
    type(ft_status_t), intent(out) :: status
    integer :: i, j, held

    if (size(idx) > size(val)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "cannot select more entries than exist")
      return
    end if
    if (.not. all(ieee_is_finite(val))) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "selection needs finite scores")
      return
    end if
    status = ft_status_ok()
    if (size(idx) == 0) return
    held = 0
    do i = 1, size(val)
      j = held
      if (held == size(idx)) then
        if (val(i) <= val(idx(held))) cycle
        j = held - 1
      else
        held = held + 1
      end if
      do while (j >= 1)
        if (val(i) <= val(idx(j))) exit
        idx(j + 1) = idx(j)
        j = j - 1
      end do
      idx(j + 1) = i
    end do
  end subroutine ft_qwen4_top_ref

  !> Cells visible to the newest of n_seen = size(keep) tokens: the members of
  !> the budget/pool best complete blocks, plus the incomplete tail. score holds
  !> one value per complete block. Follows build_qsa_sel (qwen4exp) with
  !> set_input_kpool (llama-memory-hybrid-idx) for pools in sequence order.
  pure subroutine ft_qwen4_select_ref(keep, score, pool, budget, status)
    logical, contiguous, intent(out) :: keep(:)
    real(real32), contiguous, intent(in) :: score(:)
    integer, intent(in) :: pool, budget
    type(ft_status_t), intent(out) :: status
    integer, allocatable :: top(:)
    integer :: n_seen, i, j, astat
    logical :: ok

    n_seen = size(keep)
    ok = pool > 1 .and. budget > 0 .and. fits([n_seen])
    if (ok) ok = mod(budget, pool) == 0 .and. size(score) == n_seen / pool
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid Qwen4 index pool, budget or scores")
      return
    end if
    allocate (top(min(size(score), budget / pool)), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 selection")
      return
    end if
    call ft_qwen4_top_ref(top, score, status)
    if (.not. ft_is_ok(status)) return
    keep = .false.
    do i = 1, size(top)
      do j = 1, pool
        keep((top(i) - 1) * pool + j) = .true.
      end do
    end do
    do i = (n_seen / pool) * pool + 1, n_seen
      keep(i) = .true.
    end do
  end subroutine ft_qwen4_select_ref

  pure logical function qsa_ok(w)
    type(ft_qwen4_qsa_t), intent(in) :: w
    integer :: nq, nk, ni
    qsa_ok = .false.
    if (.not. fits([2, w%d_head, w%n_head]) .or. .not. fits([w%d_head, w%n_kv])) return
    if (.not. fits([w%d_index, w%n_index])) return
    if (w%pool < 2 .or. w%budget < 1) return
    if (mod(w%budget, w%pool) /= 0 .or. mod(w%n_head, w%n_kv) /= 0) return
    if (.not. rope_ok(w%sections, w%n_rot, w%freq_base) .or. .not. positive(w%eps)) return
    if (w%n_rot > w%d_head .or. w%n_rot > w%d_index) return
    nq = w%d_head * w%n_head
    nk = w%d_head * w%n_kv
    ni = w%d_index * w%n_index
    if (.not. fits([w%n_embd, 2 * nq]) .or. .not. fits([w%n_embd, ni])) return
    qsa_ok = is2(w%q, w%n_embd, 2 * nq) .and. is2(w%k, w%n_embd, nk) .and. is2(w%v, w%n_embd, nk) .and. &
      is2(w%out, nq, w%n_embd) .and. is1(w%q_norm, w%d_head) .and. is1(w%k_norm, w%d_head) .and. &
      is2(w%index_q, w%n_embd, ni) .and. is2(w%index_k, w%n_embd, w%d_index) .and. &
      is1(w%index_q_norm, w%d_index) .and. is1(w%index_k_norm, w%d_index)
  end function qsa_ok

  pure subroutine ft_qwen4_qsa_init(state, w, capacity, status)
    type(ft_qwen4_qsa_state_t), intent(out) :: state
    type(ft_qwen4_qsa_t), intent(in) :: w
    integer, intent(in) :: capacity
    type(ft_status_t), intent(out) :: status
    integer :: astat
    if (.not. qsa_ok(w)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 sparse attention shapes or values are invalid")
      return
    end if
    if (.not. fits([w%d_head, w%n_kv, capacity]) .or. .not. fits([w%d_index, capacity])) then
      status = ft_status_err(FT_ERR_LIMIT, "Qwen4 sparse attention capacity is out of range")
      return
    end if
    allocate (state%pos(capacity), state%k(w%d_head, w%n_kv, capacity), state%v(w%d_head, w%n_kv, capacity), &
              state%index_key(w%d_index, capacity), state%pooled(w%d_index, capacity / w%pool), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 sparse attention cache")
      return
    end if
    state%capacity = capacity
    status = ft_status_ok()
  end subroutine ft_qwen4_qsa_init

  !> Old cells stay in memory but are never read, since only 1..n are live.
  pure subroutine ft_qwen4_qsa_reset(state)
    type(ft_qwen4_qsa_state_t), intent(inout) :: state
    state%n = 0
  end subroutine ft_qwen4_qsa_reset

  !> Sparse attention over a chunk of text tokens. Follows build_layer_attn,
  !> build_qsa_sel and build_attn_qsa (qwen4exp), build_attn_mha (llama-graph)
  !> without flash attention, and ggml_compute_forward_lightning_indexer (ops).
  !> All keys and values are stored first, then each token reads only blocks
  !> complete at its own rank and its own tail.
  !>   K_p = rope(norm(mean of raw index keys in block p), first position of p)
  !>   score_p = sum_h max(q_h . K_p, 0) / sqrt(d_index)
  !> keep(cell, t), if present, returns the selection.
  pure subroutine ft_qwen4_qsa_ref(y, state, x, pos, w, status, keep)
    real(real32), contiguous, intent(out) :: y(:, :)
    type(ft_qwen4_qsa_state_t), intent(inout) :: state
    real(real32), contiguous, intent(in) :: x(:, :)
    integer(int32), contiguous, intent(in) :: pos(:)
    type(ft_qwen4_qsa_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    logical, contiguous, intent(out), optional :: keep(:, :)
    real(real32), allocatable :: qg(:, :), q(:, :), kv(:), idx_q(:), head(:), cs(:), sn(:)
    real(real32), allocatable :: score(:), logit(:), prob(:), mixed(:)
    logical, allocatable :: sel(:)
    real(real32) :: scale, idx_scale, neg_inf, term
    real(real64) :: acc
    integer :: n_tok, n0, t, cell, p, h, m, i, j, seen, padded, base, astat
    logical :: ok

    n_tok = size(x, 2)
    ok = qsa_ok(w) .and. fits([size(x, 1), n_tok])
    if (ok) ok = size(x, 1) == w%n_embd .and. all(shape(y) == shape(x)) .and. size(pos) == n_tok
    if (ok) ok = state%capacity > 0 .and. state%n >= 0 .and. state%n <= state%capacity .and. allocated(state%pos)
    if (ok) ok = size(state%pos) == state%capacity .and. is3(state%k, w%d_head, w%n_kv, state%capacity) .and. &
      is3(state%v, w%d_head, w%n_kv, state%capacity) .and. is2(state%index_key, w%d_index, state%capacity) .and. &
      is2(state%pooled, w%d_index, state%capacity / w%pool)
    if (ok) ok = all(ieee_is_finite(x))
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 sparse attention shapes or values are invalid")
      return
    end if
    n0 = state%n
    if (n_tok > state%capacity - n0) then
      status = ft_status_err(FT_ERR_LIMIT, "Qwen4 sparse attention cache is full")
      return
    end if
    ok = pos(1) >= 0
    if (ok .and. n0 > 0) ok = pos(1) > state%pos(n0)
    do t = 2, n_tok
      if (pos(t) <= pos(t - 1)) ok = .false.
    end do
    if (present(keep)) ok = ok .and. size(keep, 1) == n0 + n_tok .and. size(keep, 2) == n_tok
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 text positions must increase and match the selection")
      return
    end if
    allocate (qg(2 * w%d_head, w%n_head), q(w%d_head, w%n_head), kv(w%d_head * w%n_kv), &
              idx_q(w%d_index * w%n_index), head(max(w%d_head, w%d_index)), cs(w%n_rot / 2), sn(w%n_rot / 2), &
              score((n0 + n_tok) / w%pool), logit(n0 + n_tok + 3), prob(n0 + n_tok + 3), &
              mixed(w%d_head * w%n_head), sel(n0 + n_tok), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 sparse attention")
      return
    end if
    neg_inf = transfer(NEG_INF_BITS, 0.0_real32)
    scale = 1.0_real32 / sqrt(real(w%d_head, real32))
    idx_scale = 1.0_real32 / sqrt(real(w%d_index, real32))

    do t = 1, n_tok
      cell = n0 + t
      state%pos(cell) = pos(t)
      call ft_matvec_f32_ref(state%index_key(:, cell), w%index_k, x(:, t))
      call text_rope(cs, sn, pos(t), w, status)
      if (.not. ft_is_ok(status)) return
      call ft_matvec_f32_ref(kv, w%k, x(:, t))
      do h = 1, w%n_kv
        base = (h - 1) * w%d_head
        call ft_rmsnorm_f32_ref(state%k(:, h, cell), kv(base + 1:base + w%d_head), w%k_norm, w%eps)
        call ft_rope_apply_neox_ref(state%k(:, h, cell), 1, w%d_head, w%n_rot, cs, sn)
      end do
      call ft_matvec_f32_ref(kv, w%v, x(:, t))
      do h = 1, w%n_kv
        do i = 1, w%d_head
          state%v(i, h, cell) = kv((h - 1) * w%d_head + i)
        end do
      end do
    end do

    ! Pool only the blocks completed by this chunk. Older ones are cached.
    do p = n0 / w%pool + 1, (n0 + n_tok) / w%pool
      base = (p - 1) * w%pool
      do i = 1, w%d_index
        term = state%index_key(i, base + 1)
        do j = 2, w%pool
          term = term + state%index_key(i, base + j)
        end do
        head(i) = term * (1.0_real32 / real(w%pool, real32))
      end do
      call ft_rmsnorm_f32_ref(state%pooled(:, p), head(1:w%d_index), w%index_k_norm, w%eps)
      call text_rope(cs, sn, state%pos(base + 1), w, status, pooled=.true.)
      if (.not. ft_is_ok(status)) return
      call ft_rope_apply_neox_ref(state%pooled(:, p), 1, w%d_index, w%n_rot, cs, sn)
    end do

    do t = 1, n_tok
      seen = n0 + t
      call text_rope(cs, sn, pos(t), w, status)
      if (.not. ft_is_ok(status)) return
      call ft_matvec_f32_ref(idx_q, w%index_q, x(:, t))
      do h = 1, w%n_index
        base = (h - 1) * w%d_index
        head(1:w%d_index) = idx_q(base + 1:base + w%d_index)
        call ft_rmsnorm_f32_ref(idx_q(base + 1:base + w%d_index), head(1:w%d_index), w%index_q_norm, w%eps)
      end do
      call ft_rope_apply_neox_ref(idx_q, w%n_index, w%d_index, w%n_rot, cs, sn)
      do p = 1, seen / w%pool
        score(p) = 0.0_real32
        do h = 1, w%n_index
          base = (h - 1) * w%d_index
          term = ft_dot_f32_ref(idx_q(base + 1:base + w%d_index), state%pooled(:, p), w%d_index)
          score(p) = score(p) + max(term, 0.0_real32) * idx_scale
        end do
      end do
      call ft_qwen4_select_ref(sel(1:seen), score(1:seen / w%pool), w%pool, w%budget, status)
      if (.not. ft_is_ok(status)) return
      if (present(keep)) then
        keep(:, t) = .false.
        keep(1:seen, t) = sel(1:seen)
      end if

      do h = 1, w%n_head
        call ft_matvec_f32_ref(qg(:, h), w%q(:, (h - 1) * 2 * w%d_head + 1:h * 2 * w%d_head), x(:, t))
        call ft_rmsnorm_f32_ref(q(:, h), qg(1:w%d_head, h), w%q_norm, w%eps)
        call ft_rope_apply_neox_ref(q(:, h), 1, w%d_head, w%n_rot, cs, sn)
      end do
      ! The masked row is padded so that the softmax lanes match the source,
      ! whose rows are a multiple of four long.
      padded = 4 * ((seen + 3) / 4)
      do h = 1, w%n_head
        m = (h - 1) / (w%n_head / w%n_kv) + 1
        logit(1:padded) = neg_inf
        do j = 1, seen
          if (sel(j)) logit(j) = ft_dot_f32_ref(state%k(:, m, j), q(:, h), w%d_head) * scale
        end do
        call ft_softmax_f32_ref(prob, logit, padded)
        do i = 1, w%d_head
          acc = 0.0_real64
          do j = 1, seen
            if (.not. sel(j)) cycle
            term = state%v(i, m, j) * prob(j)
            acc = acc + real(term, real64)
          end do
          mixed((h - 1) * w%d_head + i) = real(acc, real32) * sigmoid(qg(w%d_head + i, h))
        end do
      end do
      call ft_matvec_f32_ref(y(:, t), w%out, mixed)
    end do
    ! Commit last. A rejected chunk leaves only dead cells behind.
    state%n = n0 + n_tok
  end subroutine ft_qwen4_qsa_ref

  !> Rotary table of a text position, [p, p, p, 0] as llama_batch expands it.
  !> The hybrid index memory uses [p, p, p, p] for a pooled key.
  pure subroutine text_rope(cs, sn, p, w, status, pooled)
    real(real32), contiguous, intent(out) :: cs(:), sn(:)
    integer(int32), intent(in) :: p
    type(ft_qwen4_qsa_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: pooled
    integer(int32) :: last
    last = 0_int32
    if (present(pooled)) last = merge(p, 0_int32, pooled)
    call ft_qwen4_rope_table_ref(cs, sn, [p, p, p, last], w%sections, w%n_rot, w%freq_base, status)
  end subroutine text_rope

  !> Routed experts plus the gated shared expert for one token. Follows
  !> build_layer_ffn (qwen4exp) and build_moe_ffn (llama-graph) with softmax
  !> gating, normalized weights, SiLU and no expert bias or weight scale.
  !>   p = softmax(R x);  a_e = p_e / max(sum over the chosen p, 2^-14)
  !>   y = sum_e a_e down_e^T (silu(gate_e x) * up_e x) + sigmoid(r x) shared(x)
  pure subroutine ft_qwen4_moe_ref(y, x, w, status, chosen, weights)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:)
    type(ft_qwen4_moe_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status
    integer, contiguous, intent(out), optional :: chosen(:)
    real(real32), contiguous, intent(out), optional :: weights(:)
    real(real32), allocatable :: logit(:), prob(:), g(:), u(:), act(:), out(:)
    integer, allocatable :: top(:)
    real(real32) :: denom, a
    real(real64) :: acc
    integer :: i, e, n, astat
    logical :: ok

    ok = fits([w%n_embd, w%n_expert]) .and. fits([w%n_embd, w%n_ff, w%n_expert]) .and. &
      fits([w%n_embd, w%n_ff_shared]) .and. w%n_used >= 1 .and. w%n_used <= w%n_expert
    if (ok) ok = size(x) == w%n_embd .and. size(y) == w%n_embd .and. is2(w%router, w%n_embd, w%n_expert) .and. &
      is3(w%gate, w%n_embd, w%n_ff, w%n_expert) .and. is3(w%up, w%n_embd, w%n_ff, w%n_expert) .and. &
      is3(w%down, w%n_ff, w%n_embd, w%n_expert) .and. is2(w%shared_gate, w%n_embd, w%n_ff_shared) .and. &
      is2(w%shared_up, w%n_embd, w%n_ff_shared) .and. is2(w%shared_down, w%n_ff_shared, w%n_embd) .and. &
      is1(w%shared_router, w%n_embd)
    if (ok .and. present(chosen)) ok = size(chosen) == w%n_used
    if (ok .and. present(weights)) ok = size(weights) == w%n_used
    if (ok) ok = all(ieee_is_finite(x))
    if (.not. ok) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 expert shapes or values are invalid")
      return
    end if
    n = max(w%n_ff, w%n_ff_shared)
    allocate (logit(w%n_expert), prob(w%n_expert), top(w%n_used), g(n), u(n), act(n), out(w%n_embd), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory in Qwen4 experts")
      return
    end if
    call ft_matvec_f32_ref(logit, w%router, x)
    if (.not. all(ieee_is_finite(logit))) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "Qwen4 routing needs finite logits")
      return
    end if
    call ft_softmax_f32_ref(prob, logit, w%n_expert)
    call ft_qwen4_top_ref(top, prob, status)
    if (.not. ft_is_ok(status)) return
    acc = 0.0_real64
    do i = 1, w%n_used
      acc = acc + real(prob(top(i)), real64)
    end do
    denom = max(real(acc, real32), 6.103515625e-5_real32)
    y = 0.0_real32
    do i = 1, w%n_used
      e = top(i)
      a = prob(e) / denom
      call ft_matvec_f32_ref(g, w%gate(:, :, e), x)
      call ft_matvec_f32_ref(u, w%up(:, :, e), x)
      call ft_swiglu_f32_ref(act, g, u, w%n_ff)
      call ft_matvec_f32_ref(out, w%down(:, :, e), act)
      call add_scaled(y, out, a)
      if (present(chosen)) chosen(i) = e
      if (present(weights)) weights(i) = a
    end do
    call ft_matvec_f32_ref(g, w%shared_gate, x)
    call ft_matvec_f32_ref(u, w%shared_up, x)
    call ft_swiglu_f32_ref(act, g, u, w%n_ff_shared)
    call ft_matvec_f32_ref(out, w%shared_down, act)
    call add_scaled(y, out, sigmoid(ft_dot_f32_ref(w%shared_router, x, w%n_embd)))
  end subroutine ft_qwen4_moe_ref

  pure subroutine add_scaled(y, x, a)
    real(real32), contiguous, intent(inout) :: y(:)
    real(real32), contiguous, intent(in) :: x(:)
    real(real32), intent(in) :: a
    integer :: i
    do i = 1, size(y)
      y(i) = y(i) + x(i) * a
    end do
  end subroutine add_scaled
end module ft_qwen4_ref
