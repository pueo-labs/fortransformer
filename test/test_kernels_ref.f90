!> Unit and property tests for Wave 3 reference kernels (ft_kernels_ref):
!> K3 embedding, K4 matvec, K7 RMSNorm, K8 RoPE, K9 softmax & GQA attention
!> (8:4 and 6:2 vs explicit KV duplication + 4:4 control), K11 SiLU/SwiGLU,
!> K12 residual add, K13 argmax tie rule, and SSE2 non-FMA ggml_v_expf (#18).
program test_kernels_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan, ieee_value, &
                                           ieee_quiet_nan
  use ft_kinds, only: int32, real32, real64
  use ft_kernels_ref, only: ft_v_expf_sse2_ref, ft_embed_f32_ref, ft_dot_f32_ref, &
                            ft_matvec_f32_ref, ft_rmsnorm_f32_ref, &
                            ft_rope_table_ref, ft_rope_apply_normal_ref, &
                            ft_softmax_f32_ref, ft_attention_head_f32_ref, &
                            ft_attention_gqa_f32_ref, ft_silu_f32_ref, &
                            ft_swiglu_f32_ref, ft_residual_add_f32_ref, &
                            ft_argmax_f32_ref
  implicit none

  call test_sse2_expf()
  call test_embed_and_matvec()
  call test_rmsnorm()
  call test_rope()
  call test_softmax()
  call test_gqa_attention()
  call test_silu_swiglu_residual()
  call check_saturation()
  call test_argmax_ties()

  print '(a)', "test_kernels_ref: all Wave 3 reference kernel checks passed"

contains

  subroutine assert_bits_eq(a, b, msg)
    real(real32), intent(in) :: a, b
    character(len=*), intent(in) :: msg

    if (transfer(a, 0_int32) /= transfer(b, 0_int32)) then
      print '(a,a,a,es14.6,a,es14.6)', "FAIL (bits): ", msg, " got=", a, " exp=", b
      error stop 1
    end if
  end subroutine assert_bits_eq

  subroutine assert_close(a, b, tol, msg)
    real(real32), intent(in) :: a, b, tol
    character(len=*), intent(in) :: msg

    if (abs(a - b) > tol .or. ieee_is_nan(a)) then
      print '(a,a,a,es14.6,a,es14.6,a,es12.4)', "FAIL (close): ", msg, &
        " got=", a, " exp=", b, " tol=", tol
      error stop 1
    end if
  end subroutine assert_close

  subroutine test_sse2_expf()
    integer :: i
    real(real32) :: x, y, nan_val
    real(real64) :: exact, ulp_err, max_ulp

    ! Exact identity at x = 0
    call assert_bits_eq(ft_v_expf_sse2_ref(0.0_real32), 1.0_real32, "expf(0) == 1.0")

    ! Normal range [-87, 87]: must stay inside ggml's 1.95 ulp stated bound
    max_ulp = 0.0_real64
    do i = -870, 870
      x = real(i, real32) * 0.1_real32
      y = ft_v_expf_sse2_ref(x)
      exact = exp(real(x, real64))
      if (exact > real(tiny(1.0_real32), real64) .and. &
          exact < real(huge(1.0_real32), real64)) then
        ulp_err = abs(real(y, real64) - exact) / &
                  real(spacing(real(exact, real32)), real64)
        if (ulp_err > max_ulp) max_ulp = ulp_err
      end if
    end do
    if (max_ulp > 1.96_real64) then
      print '(a,f8.3)', "FAIL: SSE2 expf max ulp error exceeded 1.96: ", max_ulp
      error stop 1
    end if

    ! Special-range branch 126 < |n| <= 192 (subnormals near x = -88..-103, Issue #18)
    y = ft_v_expf_sse2_ref(-90.0_real32)
    if (.not. (y > 0.0_real32 .and. ieee_is_finite(y))) then
      error stop "FAIL: SSE2 expf(-90) must be positive finite subnormal"
    end if
    exact = exp(-90.0_real64)
    if (abs(real(y, real64) - exact) > 1.0e-42_real64) then
      error stop "FAIL: SSE2 expf(-90) subnormal accuracy"
    end if

    y = ft_v_expf_sse2_ref(-102.0_real32)
    if (.not. (y > 0.0_real32 .and. ieee_is_finite(y))) then
      error stop "FAIL: SSE2 expf(-102) must be positive finite subnormal"
    end if

    ! Special-range branch |n| > 192 (underflow flush to 0 and overflow flush to +Inf)
    call assert_bits_eq(ft_v_expf_sse2_ref(-140.0_real32), 0.0_real32, "expf(-140) == 0")
    call assert_bits_eq(ft_v_expf_sse2_ref(-1000.0_real32), 0.0_real32, "expf(-1000) == 0")

    y = ft_v_expf_sse2_ref(140.0_real32)
    if (ieee_is_finite(y) .or. ieee_is_nan(y) .or. .not. (y > 0.0_real32)) then
      error stop "FAIL: SSE2 expf(+140) must be +Inf"
    end if
    ! x = 88.5 enters 126 < n <= 192 special branch and stays finite (< huge(1.0_real32))
    y = ft_v_expf_sse2_ref(88.5_real32)
    if (.not. (ieee_is_finite(y) .and. y > 2.5e38_real32)) then
      error stop "FAIL: SSE2 expf(+88.5) must be finite near 2.72e38"
    end if
    ! x = 89.0 (> ln(FLT_MAX) = 88.723) overflows to +Inf in 126 < n <= 192 branch
    y = ft_v_expf_sse2_ref(89.0_real32)
    if (ieee_is_finite(y) .or. ieee_is_nan(y)) then
      error stop "FAIL: SSE2 expf(+89.0) must flush to +Inf"
    end if

    ! NaN propagates as NaN
    nan_val = ieee_value(0.0_real32, ieee_quiet_nan)
    y = ft_v_expf_sse2_ref(nan_val)
    if (.not. ieee_is_nan(y)) error stop "FAIL: SSE2 expf(NaN) must return NaN"
  end subroutine test_sse2_expf

  subroutine test_embed_and_matvec()
    real(real32) :: emb(4, 3), row(4)
    real(real32) :: w(3, 2), x(3), y(2)
    real(real32) :: a(4), b(4), d_val

    emb(:, 1) = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    emb(:, 2) = [5.0_real32, 6.0_real32, 7.0_real32, 8.0_real32]
    emb(:, 3) = [-1.0_real32, -2.0_real32, -3.0_real32, -4.0_real32]

    call ft_embed_f32_ref(row, emb, 0_int32)
    call assert_bits_eq(row(1), 1.0_real32, "embed id=0 elem 1")
    call assert_bits_eq(row(4), 4.0_real32, "embed id=0 elem 4")
    call ft_embed_f32_ref(row, emb, 2_int32)
    call assert_bits_eq(row(1), -1.0_real32, "embed id=2 elem 1")
    call assert_bits_eq(row(4), -4.0_real32, "embed id=2 elem 4")

    w(:, 1) = [1.0_real32, 2.0_real32, 3.0_real32]
    w(:, 2) = [4.0_real32, -5.0_real32, 6.0_real32]
    x = [2.0_real32, 3.0_real32, -1.0_real32]
    call ft_matvec_f32_ref(y, w, x)
    call assert_bits_eq(y(1), 5.0_real32, "matvec col 1")
    call assert_bits_eq(y(2), -13.0_real32, "matvec col 2")

    ! Binary64 accumulation preserves small terms next to 1e8 (lost in binary32 sum)
    a = [1.0e8_real32, 1.0_real32, 1.0_real32, -1.0e8_real32]
    b = [1.0_real32, 1.0_real32, 1.0_real32, 1.0_real32]
    d_val = ft_dot_f32_ref(a, b, 4)
    call assert_bits_eq(d_val, 2.0_real32, "dot binary64 cancellation")
  end subroutine test_embed_and_matvec

  subroutine test_rmsnorm()
    real(real32) :: x(2), w(2), y(2), z(4), wz(4), yz(4)
    real(real32) :: rms

    x = [3.0_real32, 4.0_real32]
    w = [2.0_real32, 0.5_real32]
    call ft_rmsnorm_f32_ref(y, x, w, 0.0_real32)
    rms = sqrt(12.5_real32)
    call assert_close(y(1), (3.0_real32 / rms) * 2.0_real32, 1.0e-6_real32, "rmsnorm(1)")
    call assert_close(y(2), (4.0_real32 / rms) * 0.5_real32, 1.0e-6_real32, "rmsnorm(2)")

    ! All-zero input stays finite thanks to eps
    z = 0.0_real32
    wz = 1.0_real32
    call ft_rmsnorm_f32_ref(yz, z, wz, 1.0e-5_real32)
    call assert_bits_eq(yz(1), 0.0_real32, "rmsnorm zero input")
    call assert_bits_eq(yz(4), 0.0_real32, "rmsnorm zero input last")
  end subroutine test_rmsnorm

  subroutine test_rope()
    real(real32) :: cs(4), sn(4), vec(12), orig_norm, new_norm
    real(real32) :: c0, s0
    integer :: i

    ! Pair 0 at pos 8191 must equal cos(8191.0f), sin(8191.0f) bit-for-bit (#21)
    call ft_rope_table_ref(cs, sn, 8191, 8, 10000.0_real32)
    c0 = cos(8191.0_real32)
    s0 = sin(8191.0_real32)
    call assert_bits_eq(cs(1), c0, "RoPE pair-0 cos exact at pos=8191")
    call assert_bits_eq(sn(1), s0, "RoPE pair-0 sin exact at pos=8191")

    ! Partial rotary (d_h=6, n_rot=4, n_heads=2): channels 5..6 untouched bit-for-bit
    call ft_rope_table_ref(cs, sn, 7, 4, 10000.0_real32)
    do i = 1, 12
      vec(i) = real(i, real32) * 0.25_real32
    end do
    orig_norm = sqrt(vec(1)*vec(1) + vec(2)*vec(2) + vec(3)*vec(3) + vec(4)*vec(4))
    call ft_rope_apply_normal_ref(vec, 2, 6, 4, cs, sn)
    new_norm = sqrt(vec(1)*vec(1) + vec(2)*vec(2) + vec(3)*vec(3) + vec(4)*vec(4))
    call assert_close(new_norm, orig_norm, 1.0e-5_real32, "RoPE norm preservation")
    call assert_bits_eq(vec(5), 1.25_real32, "RoPE unrotated ch 5 head 1")
    call assert_bits_eq(vec(6), 1.50_real32, "RoPE unrotated ch 6 head 1")
    call assert_bits_eq(vec(11), 2.75_real32, "RoPE unrotated ch 5 head 2")
    call assert_bits_eq(vec(12), 3.00_real32, "RoPE unrotated ch 6 head 2")
  end subroutine test_rope

  subroutine test_softmax()
    real(real32) :: x1(1), y1(1), x4(4), y4(4), x9(9), y9(9)
    real(real64) :: tot
    integer :: i

    ! Length 1 is exact 1.0
    x1 = [42.0_real32]
    call ft_softmax_f32_ref(y1, x1, 1)
    call assert_bits_eq(y1(1), 1.0_real32, "softmax n=1")

    ! Shift stability on block-of-4
    x4 = [1000.0_real32, 1000.0_real32, 1000.0_real32, 1000.0_real32]
    call ft_softmax_f32_ref(y4, x4, 4)
    do i = 1, 4
      call assert_bits_eq(y4(i), 0.25_real32, "softmax shift invariance")
    end do

    ! expf can round this input up one bit on x86. The reciprocal of
    ! 1 + exp(-20.465f) rounds to 1 in binary32, exposing the tail bit.
    x9(1:2) = [0.0_real32, -20.465_real32]
    call ft_softmax_f32_ref(y9(1:2), x9(1:2), 2)
    call assert_bits_eq(y9(2), transfer(int(z'30B1F099',int32),0.0_real32), "softmax tail rounding")

    ! Block-of-4 + scalar tail + masked huge negative entry
    x9 = [1.0_real32, 2.0_real32, -1.0e9_real32, 0.5_real32, &
          -1.0_real32, 2.0_real32, 0.0_real32, -50.0_real32, 1.5_real32]
    call ft_softmax_f32_ref(y9, x9, 9)
    call assert_bits_eq(y9(3), 0.0_real32, "softmax masked -1e9 -> 0")
    tot = 0.0_real64
    do i = 1, 9
      if (.not. (y9(i) >= 0.0_real32 .and. ieee_is_finite(y9(i)))) then
        error stop "FAIL: softmax produced negative or non-finite entry"
      end if
      tot = tot + real(y9(i), real64)
    end do
    if (abs(tot - 1.0_real64) > 1.0e-6_real64) then
      error stop "FAIL: softmax probabilities do not sum to 1"
    end if
  end subroutine test_softmax

  subroutine test_gqa_attention()
    ! Test 1: 8:4 GQA (G=2, stories260K ratio) vs explicit 8:8 duplicated KV
    call check_gqa_vs_dup(8, 4, 8, 9)
    ! Test 2: 6:2 GQA (G=3 > 2, Issue #8 explicit requirement) vs explicit 6:6 duplicated KV
    call check_gqa_vs_dup(6, 2, 4, 7)
    ! Test 3: 4:4 MHA equal-count control vs single-head kernel
    call check_mha_control(4, 4, 5)
  end subroutine test_gqa_attention

  subroutine check_gqa_vs_dup(n_heads, n_kv_heads, d_h, max_pos)
    integer, intent(in) :: n_heads, n_kv_heads, d_h, max_pos
    real(real32), allocatable :: q(:), k_gqa(:, :, :), v_gqa(:, :, :)
    real(real32), allocatable :: k_dup(:, :, :), v_dup(:, :, :)
    real(real32), allocatable :: out_gqa(:), out_dup(:), scores(:), probs(:)
    integer :: h, kv_h, g_ratio, c, t, n_pos, i

    g_ratio = n_heads / n_kv_heads
    allocate (q(d_h * n_heads), out_gqa(d_h * n_heads), out_dup(d_h * n_heads))
    allocate (k_gqa(d_h, n_kv_heads, max_pos), v_gqa(d_h, n_kv_heads, max_pos))
    allocate (k_dup(d_h, n_heads, max_pos), v_dup(d_h, n_heads, max_pos))
    allocate (scores(max_pos), probs(max_pos))

    do i = 1, d_h * n_heads
      q(i) = sin(real(i * 13, real32)) * 0.7_real32
    end do
    do t = 1, max_pos
      do kv_h = 1, n_kv_heads
        do c = 1, d_h
          k_gqa(c, kv_h, t) = cos(real(c * 7 + kv_h * 19 + t * 29, real32)) * 0.6_real32
          v_gqa(c, kv_h, t) = sin(real(c * 11 + kv_h * 23 + t * 31, real32)) * 0.5_real32
        end do
      end do
      do h = 1, n_heads
        kv_h = (h - 1) / g_ratio + 1
        k_dup(:, h, t) = k_gqa(:, kv_h, t)
        v_dup(:, h, t) = v_gqa(:, kv_h, t)
      end do
    end do

    do n_pos = 1, max_pos, 2
      call ft_attention_gqa_f32_ref(out_gqa, q, k_gqa, v_gqa, n_pos, &
                                    n_heads, n_kv_heads, d_h, scores, probs)
      call ft_attention_gqa_f32_ref(out_dup, q, k_dup, v_dup, n_pos, &
                                    n_heads, n_heads, d_h, scores, probs)
      do i = 1, d_h * n_heads
        call assert_bits_eq(out_gqa(i), out_dup(i), "GQA vs duplicated KV")
      end do
    end do

    deallocate (q, out_gqa, out_dup, k_gqa, v_gqa, k_dup, v_dup, scores, probs)
  end subroutine check_gqa_vs_dup

  subroutine check_mha_control(n_heads, d_h, n_pos)
    integer, intent(in) :: n_heads, d_h, n_pos
    real(real32), allocatable :: q(:), k_lay(:, :, :), v_lay(:, :, :)
    real(real32), allocatable :: out_all(:), out_h(:), q_h(:), kh(:, :), vh(:, :)
    real(real32), allocatable :: scores(:), probs(:)
    real(real32) :: scale_val
    integer :: h, c, t, base

    allocate (q(d_h * n_heads), out_all(d_h * n_heads), out_h(d_h), q_h(d_h))
    allocate (k_lay(d_h, n_heads, n_pos), v_lay(d_h, n_heads, n_pos))
    allocate (kh(d_h, n_pos), vh(d_h, n_pos), scores(n_pos), probs(n_pos))

    do h = 1, n_heads
      base = (h - 1) * d_h
      do c = 1, d_h
        q(base + c) = real(h * 3 - c, real32) * 0.2_real32
        do t = 1, n_pos
          k_lay(c, h, t) = real(t - c + h, real32) * 0.15_real32
          v_lay(c, h, t) = real(t * 2 + c - h, real32) * 0.1_real32
        end do
      end do
    end do

    call ft_attention_gqa_f32_ref(out_all, q, k_lay, v_lay, n_pos, &
                                  n_heads, n_heads, d_h, scores, probs)
    scale_val = 1.0_real32 / sqrt(real(d_h, real32))
    do h = 1, n_heads
      base = (h - 1) * d_h
      q_h = q(base + 1:base + d_h)
      do t = 1, n_pos
        kh(:, t) = k_lay(:, h, t)
        vh(:, t) = v_lay(:, h, t)
      end do
      call ft_attention_head_f32_ref(out_h, q_h, kh, vh, n_pos, d_h, scale_val, scores, probs)
      do c = 1, d_h
        call assert_bits_eq(out_all(base + c), out_h(c), "MHA control vs single-head")
      end do
    end do

    deallocate (q, out_all, out_h, q_h, k_lay, v_lay, kh, vh, scores, probs)
  end subroutine check_mha_control

  subroutine check_saturation()
    use, intrinsic :: ieee_exceptions, only: ieee_overflow, ieee_get_flag, ieee_set_flag
    use ft_math_portable, only: ft_exp_portable
    real(real32) :: lo, hi, x(5), y(5), up(5)
    logical :: raised

    hi = transfer(int(z'42B17218',int32),0.0_real32)
    lo = nearest(hi,-1.0_real32)
    call ieee_set_flag(ieee_overflow,.false.)
    if (.not. ieee_is_finite(ft_v_expf_sse2_ref(lo))) error stop "early saturation"
    if (.not. ieee_is_finite(ft_exp_portable(lo))) error stop "early portable saturation"
    if (ieee_is_finite(ft_v_expf_sse2_ref(hi))) error stop "late saturation"
    if (ieee_is_finite(ft_exp_portable(hi))) error stop "late portable saturation"
    x = [-hi,-huge(hi),-90.0_real32,-100.0_real32,-hi]
    up = 1.0_real32
    call ft_silu_f32_ref(y,x,5)
    if (any(transfer(y,[0_int32]) /= transfer(-0.0_real32,0_int32))) error stop "SiLU signed zero"
    call ft_swiglu_f32_ref(y,x,up,5)
    if (any(transfer(y,[0_int32]) /= transfer(-0.0_real32,0_int32))) error stop "SwiGLU signed zero"
    x = -lo
    call ft_silu_f32_ref(y,x,5)
    if (any(y >= 0.0_real32) .or. .not.all(ieee_is_finite(y))) error stop "early SiLU saturation"
    call ft_swiglu_f32_ref(y,x,up,5)
    if (any(y >= 0.0_real32) .or. .not.all(ieee_is_finite(y))) error stop "early SwiGLU saturation"
    call ieee_get_flag(ieee_overflow,raised)
    if (raised) error stop "spurious activation overflow"
  end subroutine check_saturation

  subroutine test_silu_swiglu_residual()
    real(real32) :: x(7), g(7), ys(7), ysw(7), h(4), d(4)
    integer :: i

    x = [0.0_real32, -200.0_real32, -104.0_real32, -88.0_real32, &
         2.0_real32, -1.0_real32, 20.0_real32]
    g = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32, &
         0.5_real32, -2.0_real32, 1.5_real32]

    call ft_silu_f32_ref(ys, x, 7)
    call assert_bits_eq(ys(1), 0.0_real32, "silu(0) == 0")
    if (.not. ieee_is_finite(ys(2)) .or. abs(ys(2)) > 0.0_real32) then
      error stop "FAIL: silu(-200) must be +/-0"
    end if
    if (.not. ieee_is_finite(ys(3)) .or. abs(ys(3)) > 0.0_real32) then
      error stop "FAIL: silu(-104) must be +/-0"
    end if
    if (.not. (ieee_is_finite(ys(4)) .and. ys(4) < 0.0_real32)) then
      error stop "FAIL: silu(-88) must be small negative finite"
    end if
    call assert_close(ys(5), 2.0_real32 / (1.0_real32 + exp(-2.0_real32)), 1.0e-6_real32, "silu(2)")
    call assert_close(ys(7), 20.0_real32, 1.0e-5_real32, "silu(20)")

    call ft_swiglu_f32_ref(ysw, x, g, 7)
    do i = 1, 7
      call assert_bits_eq(ysw(i), ys(i) * g(i), "swiglu == silu * up")
    end do

    h = [1.0_real32, -2.0_real32, 3.5_real32, 0.25_real32]
    d = [0.5_real32, 2.0_real32, -1.5_real32, 0.75_real32]
    call ft_residual_add_f32_ref(h, d, 4)
    call assert_bits_eq(h(1), 1.5_real32, "res 1")
    call assert_bits_eq(h(2), 0.0_real32, "res 2")
    call assert_bits_eq(h(3), 2.0_real32, "res 3")
    call assert_bits_eq(h(4), 1.0_real32, "res 4")
  end subroutine test_silu_swiglu_residual

  subroutine test_argmax_ties()
    real(real32) :: v1(5), v2(4)
    integer(int32) :: id1, id2
    real(real32) :: b1, b2

    ! Exact tie at indices 1 and 3 (0-based): lowest ID (1) must win
    v1 = [-5.0_real32, 2.5_real32, 1.0_real32, 2.5_real32, -1.0_real32]
    call ft_argmax_f32_ref(v1, 5, id1, b1, id2, b2)
    if (id1 /= 1_int32) error stop "FAIL: exact tie did not select lowest token ID"
    if (id2 /= 3_int32) error stop "FAIL: runner-up ID wrong on exact tie"
    call assert_bits_eq(b1, 2.5_real32, "argmax top1 val")
    call assert_bits_eq(b2, 2.5_real32, "argmax top2 val")

    ! All negative logits
    v2 = [-10.0_real32, -3.5_real32, -2.0_real32, -7.0_real32]
    call ft_argmax_f32_ref(v2, 4, id1, b1, id2, b2)
    if (id1 /= 2_int32 .or. id2 /= 1_int32) error stop "FAIL: negative argmax"
    call assert_bits_eq(b1 - b2, 1.5_real32, "argmax negative margin")
  end subroutine test_argmax_ties

end program test_kernels_ref
