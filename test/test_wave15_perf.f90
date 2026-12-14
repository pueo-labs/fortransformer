!> Wave 15 verification suite:
!>   1. Standard Fortran 2018 asynchronous="yes" double-buffered stream I/O & O(1) seek
!>   2. Operator fusion (RMSNorm+Q8_0/Q8_K, RoPE+KV-store F32/F16) T0 bit-exactness
!>   3. Variant B K-quant (L1 int8 tile + scalar int32 reduction) T0 opt==par==batched
!>      bit-identity and formal T2 accuracy + exact top-1 match vs reference
program test_wave15_perf
  use, intrinsic :: iso_fortran_env, only: error_unit
  use ft_kinds, only: int8, int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
  use ft_bytes, only: ft_stream_t, ft_stream_open, ft_stream_open_async, &
                      ft_stream_close, ft_stream_seek, ft_stream_read_bytes, &
                      ft_stream_read_async, ft_stream_wait_async
  use ft_f16, only: ft_f16_init_lut
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, ft_kv_cache_t, &
                         ft_kv_cache_init, ft_kv_cache_store, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref, ft_forward_token_ref
  use ft_kernels_ref, only: ft_rmsnorm_f32_ref, ft_rope_table_ref, &
                            ft_rope_apply_neox_ref, ft_rope_apply_normal_ref, &
                            ft_argmax_f32_ref
  use ft_quant_ref, only: FT_QK8_0, ft_quantize_q8_0_ref
  use ft_kquants_ref, only: FT_QK_K, ft_quantize_q8_k_ref
  use ft_kernels_par, only: ft_rmsnorm_quant_q8_0, ft_rmsnorm_quant_q8_k, &
                            ft_rope_kv_store_f32, ft_rope_kv_store_f16
  use ft_fixture_gen, only: ft_gen_synthetic_llama_quant_gguf
  implicit none

  call ft_f16_init_lut()
  call test_async_and_seek_stream()
  call test_fused_rmsnorm_quant()
  call test_fused_rope_kv_store()
  call test_kquant_variant_b_t0_and_t2()

  print '(a)', "test_wave15_perf: all Variant B K-quant, operator fusion, and async stream checks passed"

contains

  subroutine assert_f32_bits(a, b, msg)
    real(real32), contiguous, intent(in) :: a(:), b(:)
    character(len=*), intent(in) :: msg
    integer :: i
    if (size(a) /= size(b)) error stop "size mismatch"
    do i = 1, size(a)
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) then
        write (error_unit, '(a,a,i0,2es15.7)') msg, " at i=", i, a(i), b(i)
        error stop 1
      end if
    end do
  end subroutine assert_f32_bits

  subroutine test_async_and_seek_stream()
    character(len=*), parameter :: F_TMP = "test_w15_async_tmp.bin"
    integer(int8) :: payload(4096), sync_buf(1024)
    integer(int8), asynchronous :: b1(1024), b2(1024)
    type(ft_stream_t) :: strm
    type(ft_status_t) :: st
    integer :: u, i, req1, req2

    do i = 1, 4096
      payload(i) = int(mod(i * 37, 251) - 125, int8)
    end do
    open (newunit=u, file=F_TMP, access="stream", form="unformatted", &
          status="replace", action="write")
    write (u) payload
    close (u)

    ! Test O(1) persistent seek
    call ft_stream_open(strm, F_TMP, st)
    if (.not. ft_is_ok(st)) error stop "stream open failed"
    call ft_stream_seek(strm, 2048_int64, st)
    if (.not. ft_is_ok(st)) error stop "stream seek failed"
    call ft_stream_read_bytes(strm, sync_buf, 1024_int64, st)
    if (.not. ft_is_ok(st)) error stop "stream read failed"
    if (any(sync_buf /= payload(2049:3072))) error stop "seek read mismatch"
    call ft_stream_close(strm)

    ! Test standard Fortran 2018 asynchronous="yes" double-buffered stream reads
    call ft_stream_open_async(strm, F_TMP, st)
    if (.not. ft_is_ok(st)) error stop "async open failed"
    call ft_stream_read_async(strm, 0_int64, b1, 1024_int64, req1, st)
    if (.not. ft_is_ok(st)) error stop "async read 1 failed"
    call ft_stream_wait_async(strm, req1, st)
    if (.not. ft_is_ok(st)) error stop "async wait 1 failed"
    call ft_stream_read_async(strm, 3072_int64, b2, 1024_int64, req2, st)
    if (.not. ft_is_ok(st)) error stop "async read 2 failed"
    call ft_stream_wait_async(strm, req2, st)
    if (.not. ft_is_ok(st)) error stop "async wait 2 failed"
    call ft_stream_close(strm)

    if (any(b1 /= payload(1:1024))) error stop "async b1 mismatch"
    if (any(b2 /= payload(3073:4096))) error stop "async b2 mismatch"

    open (newunit=u, file=F_TMP, status="old")
    close (u, status="delete")
  end subroutine test_async_and_seek_stream

  subroutine test_fused_rmsnorm_quant()
    integer, parameter :: N = 512
    real(real32) :: x(N), w(N), xb_ref(N), xb_fus(N)
    real(real32) :: sc8_ref(N / FT_QK8_0), sc8_fus(N / FT_QK8_0)
    real(real32) :: sck_ref(N / FT_QK_K), sck_fus(N / FT_QK_K)
    integer(int8) :: q8_ref(N), q8_fus(N), qk_ref(N), qk_fus(N)
    integer(int32) :: bs_ref(16 * (N / FT_QK_K)), bs_fus(16 * (N / FT_QK_K))
    integer :: i

    do i = 1, N
      x(i) = sin(real(i * 11, real32)) * 2.3_real32 - 0.1_real32
      w(i) = 0.7_real32 + 0.3_real32 * cos(real(i * 5, real32))
    end do

    call ft_rmsnorm_f32_ref(xb_ref, x, w, 1.0e-5_real32)
    call ft_quantize_q8_0_ref(xb_ref, N, sc8_ref, q8_ref)
    call ft_rmsnorm_quant_q8_0(xb_fus, x, w, N, 1.0e-5_real32, sc8_fus, q8_fus)
    call assert_f32_bits(xb_ref, xb_fus, "fused rmsnorm+q8_0 xb mismatch")
    call assert_f32_bits(sc8_ref, sc8_fus, "fused rmsnorm+q8_0 scale mismatch")
    if (any(q8_ref /= q8_fus)) error stop "fused rmsnorm+q8_0 q mismatch"

    call ft_quantize_q8_k_ref(xb_ref, N, sck_ref, qk_ref, bs_ref)
    call ft_rmsnorm_quant_q8_k(xb_fus, x, w, N, 1.0e-5_real32, sck_fus, qk_fus, bs_fus)
    call assert_f32_bits(xb_ref, xb_fus, "fused rmsnorm+q8_k xb mismatch")
    call assert_f32_bits(sck_ref, sck_fus, "fused rmsnorm+q8_k scale mismatch")
    if (any(qk_ref /= qk_fus)) error stop "fused rmsnorm+q8_k q mismatch"
    if (any(bs_ref /= bs_fus)) error stop "fused rmsnorm+q8_k bsum mismatch"
  end subroutine test_fused_rmsnorm_quant

  subroutine test_fused_rope_kv_store()
    integer, parameter :: N_KVH = 4, D_H = 16, N_ROT = 16, N_CTX = 8
    real(real32) :: k1(N_KVH * D_H), k2(N_KVH * D_H), v(N_KVH * D_H)
    real(real32) :: cs(N_ROT / 2), sn(N_ROT / 2)
    type(ft_kv_cache_t) :: kv_ref, kv_fus, kv16_ref, kv16_fus
    type(ft_status_t) :: st
    integer :: i

    do i = 1, N_KVH * D_H
      k1(i) = sin(real(i * 7, real32))
      v(i)  = cos(real(i * 3, real32))
    end do
    call ft_rope_table_ref(cs, sn, 5, N_ROT, 10000.0_real32, 1.0_real32)

    call ft_kv_cache_init(kv_ref, 1, N_KVH, D_H, N_CTX, st, FT_KV_F32)
    call ft_kv_cache_init(kv_fus, 1, N_KVH, D_H, N_CTX, st, FT_KV_F32)
    call ft_kv_cache_init(kv16_ref, 1, N_KVH, D_H, N_CTX, st, FT_KV_F16)
    call ft_kv_cache_init(kv16_fus, 1, N_KVH, D_H, N_CTX, st, FT_KV_F16)

    ! NeoX F32
    k2 = k1
    call ft_rope_apply_neox_ref(k1, N_KVH, D_H, N_ROT, cs, sn)
    call ft_kv_cache_store(kv_ref, 1, 2, k1, v, st)
    call ft_rope_kv_store_f32(k2, v, kv_fus%k(:, :, 3, 1), kv_fus%v(:, :, 3, 1), &
                              N_KVH, D_H, N_ROT, .true., .true., cs, sn)
    call assert_f32_bits(k1, k2, "fused NeoX F32 k mismatch")
    if (any(transfer(kv_ref%k(:, :, 3, 1), [0_int32]) /= transfer(kv_fus%k(:, :, 3, 1), [0_int32]))) then
      error stop "fused NeoX F32 KV cache K mismatch"
    end if
    if (any(transfer(kv_ref%v(:, :, 3, 1), [0_int32]) /= transfer(kv_fus%v(:, :, 3, 1), [0_int32]))) then
      error stop "fused NeoX F32 KV cache V mismatch"
    end if

    ! Normal F16
    do i = 1, N_KVH * D_H
      k1(i) = sin(real(i * 13, real32))
    end do
    k2 = k1
    call ft_rope_apply_normal_ref(k1, N_KVH, D_H, N_ROT, cs, sn)
    call ft_kv_cache_store(kv16_ref, 1, 1, k1, v, st)
    call ft_rope_kv_store_f16(k2, v, kv16_fus%k_f16(:, :, 2, 1), kv16_fus%v_f16(:, :, 2, 1), &
                              N_KVH, D_H, N_ROT, .false., .true., cs, sn)
    call assert_f32_bits(k1, k2, "fused Normal F16 k mismatch")
    if (any(kv16_ref%k_f16(:, :, 2, 1) /= kv16_fus%k_f16(:, :, 2, 1))) then
      error stop "fused Normal F16 KV cache K mismatch"
    end if
    if (any(kv16_ref%v_f16(:, :, 2, 1) /= kv16_fus%v_f16(:, :, 2, 1))) then
      error stop "fused Normal F16 KV cache V mismatch"
    end if

    call ft_kv_cache_free(kv_ref); call ft_kv_cache_free(kv_fus)
    call ft_kv_cache_free(kv16_ref); call ft_kv_cache_free(kv16_fus)
  end subroutine test_fused_rope_kv_store

  subroutine test_kquant_variant_b_t0_and_t2()
    integer(int32), parameter :: TYPES(2) = [GGML_TYPE_Q4_K, GGML_TYPE_Q5_K]
    character(len=*), parameter :: F_GGUF = "test_w15_kquant_vb.gguf"
    type(ft_model_t), allocatable :: m
    type(ft_kv_cache_t) :: kv_ref, kv_opt, kv_par, kv_bat
    type(ft_workspace_t) :: ws_ref, ws_opt, ws_par, ws_bat
    type(ft_status_t) :: st
    integer(int32) :: prompt(4), id_ref, id_par, id2
    real(real32) :: max_diff, v1, v2
    integer :: u, it, i

    allocate(m)
    prompt = [1_int32, 2_int32, 3_int32, 4_int32]
    do it = 1, 2
      call ft_gen_synthetic_llama_quant_gguf(F_GGUF, 1, 256, 8, 4, 256, 32, &
                                             TYPES(it), GGML_TYPE_Q6_K, .true., .false., st)
      if (.not. ft_is_ok(st)) error stop "gen kquant gguf failed"

      call ft_model_load(F_GGUF, m, st)
      if (.not. ft_is_ok(st)) error stop "load kquant gguf failed"

      call ft_kv_cache_init(kv_ref, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st)
      call ft_kv_cache_init(kv_opt, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st)
      call ft_kv_cache_init(kv_par, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st)
      call ft_kv_cache_init(kv_bat, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 32, st)
      call ft_workspace_init(ws_ref, m%hp, st, 32)
      call ft_workspace_init(ws_opt, m%hp, st, 32)
      call ft_workspace_init(ws_par, m%hp, st, 32)
      call ft_workspace_init(ws_bat, m%hp, st, 32)

      ! Token-by-token ref, opt, par + batched par prefill
      do i = 1, 4
        call ft_forward_token_ref(m, kv_ref, ws_ref, prompt(i), i - 1, st, use_opt=.false., use_par=.false.)
        if (.not. ft_is_ok(st)) error stop "ref forward failed"
        call ft_forward_token_ref(m, kv_opt, ws_opt, prompt(i), i - 1, st, use_opt=.true., use_par=.false.)
        if (.not. ft_is_ok(st)) error stop "opt forward failed"
        call ft_forward_token_ref(m, kv_par, ws_par, prompt(i), i - 1, st, use_opt=.false., use_par=.true.)
        if (.not. ft_is_ok(st)) error stop "par forward failed"
      end do
      call ft_prefill_ref(m, kv_bat, ws_bat, prompt, st, use_opt=.false., use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "batched par prefill failed"

      ! T0: opt == par == batched_prefill bit-for-bit across Q4_K/Q5_K/Q6_K
      call assert_f32_bits(ws_opt%logits, ws_par%logits, "Variant B opt != par!")
      call assert_f32_bits(ws_par%logits, ws_bat%logits, "Variant B par != batched prefill!")

      ! T2: par vs ref within tight tolerance and exact top-1 winner match
      max_diff = maxval(abs(ws_ref%logits - ws_par%logits))
      if (max_diff > 1.0e-3_real32) then
        write (error_unit, '(a,i0,a,es12.4)') "Variant B T2 failed for case ", it, " max_diff=", max_diff
        error stop 1
      end if
      call ft_argmax_f32_ref(ws_ref%logits, m%hp%n_vocab, id_ref, v1, id2, v2)
      call ft_argmax_f32_ref(ws_par%logits, m%hp%n_vocab, id_par, v1, id2, v2)
      if (id_ref /= id_par) error stop "Variant B top-1 token mismatch vs ref!"

      call ft_workspace_free(ws_ref); call ft_workspace_free(ws_opt)
      call ft_workspace_free(ws_par); call ft_workspace_free(ws_bat)
      call ft_kv_cache_free(kv_ref); call ft_kv_cache_free(kv_opt)
      call ft_kv_cache_free(kv_par); call ft_kv_cache_free(kv_bat)
      call ft_model_free(m)
      open (newunit=u, file=F_GGUF, status="old")
      close (u, status="delete")
    end do
  end subroutine test_kquant_variant_b_t0_and_t2

end program test_wave15_perf
