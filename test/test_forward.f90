!> End-to-end offline tests for Wave 3 F32 forward pass, GQA, KV cache consistency,
!> LE/BE invariance, tied embeddings, --dump-ops/trace, and adversarial security checks.
program test_forward
  use, intrinsic :: iso_fortran_env, only: output_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED
  use ft_gguf, only: GGUF_TYPE_STRING, GGUF_TYPE_UINT32, GGML_TYPE_F32
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, &
                         ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load_f32, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_token_trace_t, ft_forward_token_ref, ft_prefill_ref, &
                        ft_generate_greedy_ref, ft_print_token_trace
  use ft_tokenizer, only: ft_tokenizer_encode
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_byte_builder_t, &
                            ft_buf_init, ft_buf_free, ft_buf_append_bytes, &
                            ft_buf_append_u32, ft_buf_append_i64, ft_buf_append_string, &
                            ft_buf_pad_to, ft_buf_write_file
  implicit none

  call test_prefill_decode_and_endian()
  call test_gqa_8_4_vs_8_8_end_to_end()
  call test_tied_vs_untied_embeddings()
  call test_dump_ops_and_trace()
  call test_security_and_limits()

  print '(a)', "test_forward: all Wave 3 forward-pass, GQA and security checks passed"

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

  subroutine assert_logits_identical(a, b, msg)
    real(real32), intent(in) :: a(:), b(:)
    character(len=*), intent(in) :: msg
    integer :: i

    if (size(a) /= size(b)) then
      print '(a,a)', "FAIL (len): ", msg
      error stop 1
    end if
    do i = 1, size(a)
      if (transfer(a(i), 0_int32) /= transfer(b(i), 0_int32)) then
        print '(a,a,a,i0,a,es14.6,a,es14.6)', "FAIL (bits): ", msg, &
          " idx=", i, " a=", a(i), " b=", b(i)
        error stop 1
      end if
    end do
  end subroutine assert_logits_identical

  !> Verify decode-after-prefill == full from-scratch re-evaluation bit-for-bit,
  !> and little-endian vs big-endian GGUF produces bit-identical logits & tokens.
  subroutine test_prefill_decode_and_endian()
    character(len=*), parameter :: P_LE = "ft_tmp_w3_le.gguf"
    character(len=*), parameter :: P_BE = "ft_tmp_w3_be.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m_le, m_be
    type(ft_kv_cache_t) :: kv_inc, kv_full, kv_be
    type(ft_workspace_t) :: ws_inc, ws_full, ws_be
    integer(int32), allocatable :: prompt_ids(:), gen_le(:), gen_be(:)
    integer(int32) :: seq(6)
    integer :: step

    call ft_gen_synthetic_llama_f32_gguf(P_LE, 2, 32, 8, 4, 64, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen P_LE"
    call ft_gen_synthetic_llama_f32_gguf(P_BE, 2, 32, 8, 4, 64, 32, .false., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen P_BE"

    call ft_model_load_f32(P_LE, m_le, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load P_LE"
    call ft_model_load_f32(P_BE, m_be, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load P_BE"

    call ft_kv_cache_init(kv_inc, m_le%hp%n_layers, m_le%hp%n_kv_heads, m_le%hp%d_head, m_le%hp%n_ctx, st)
    call ft_kv_cache_init(kv_full, m_le%hp%n_layers, m_le%hp%n_kv_heads, m_le%hp%d_head, m_le%hp%n_ctx, st)
    call ft_kv_cache_init(kv_be, m_be%hp%n_layers, m_be%hp%n_kv_heads, m_be%hp%d_head, m_be%hp%n_ctx, st)
    call ft_workspace_init(ws_inc, m_le%hp, st)
    call ft_workspace_init(ws_full, m_le%hp, st)
    call ft_workspace_init(ws_be, m_be%hp, st)

    ! Prefill 3 tokens, then incrementally decode 3 more, comparing each step
    ! against a fresh from-scratch evaluation of seq(1:step).
    seq = [1_int32, 271_int32, 276_int32, 286_int32, 280_int32, 284_int32]
    call ft_prefill_ref(m_le, kv_inc, ws_inc, seq(1:3), st)
    if (.not. ft_is_ok(st)) error stop "FAIL: prefill inc"

    do step = 4, 6
      call ft_forward_token_ref(m_le, kv_inc, ws_inc, seq(step), step - 1, st)
      if (.not. ft_is_ok(st)) error stop "FAIL: inc decode"

      call ft_kv_cache_reset(kv_full)
      call ft_prefill_ref(m_le, kv_full, ws_full, seq(1:step), st)
      if (.not. ft_is_ok(st)) error stop "FAIL: full re-eval"

      call assert_logits_identical(ws_inc%logits, ws_full%logits, &
        "decode-after-prefill vs full re-eval")
    end do

    ! LE vs BE greedy generation and final logits must be bit-identical
    call ft_kv_cache_reset(kv_inc)
    call ft_tokenizer_encode(m_le%tok, "hello world!", .true., .false., prompt_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: encode prompt"

    call ft_generate_greedy_ref(m_le, kv_inc, ws_inc, prompt_ids, 6, gen_le, st, stop_on_eos=.false.)
    if (.not. ft_is_ok(st)) error stop "FAIL: greedy LE"
    call ft_generate_greedy_ref(m_be, kv_be, ws_be, prompt_ids, 6, gen_be, st, stop_on_eos=.false.)
    if (.not. ft_is_ok(st)) error stop "FAIL: greedy BE"

    if (size(gen_le) /= 6 .or. any(gen_le /= gen_be)) then
      error stop "FAIL: LE vs BE greedy tokens differ"
    end if
    call assert_logits_identical(ws_inc%logits, ws_be%logits, "LE vs BE final logits")

    call ft_workspace_free(ws_inc)
    call ft_workspace_free(ws_full)
    call ft_workspace_free(ws_be)
    call ft_kv_cache_free(kv_inc)
    call ft_kv_cache_free(kv_full)
    call ft_kv_cache_free(kv_be)
    call ft_model_free(m_le)
    call ft_model_free(m_be)
    call remove_if_exists(P_LE)
    call remove_if_exists(P_BE)
  end subroutine test_prefill_decode_and_endian

  !> End-to-end 8:4 GQA model vs explicit 8:8 duplicated-KV model: bit-identical logits.
  subroutine test_gqa_8_4_vs_8_8_end_to_end()
    character(len=*), parameter :: P_GQA = "ft_tmp_w3_gqa84.gguf"
    character(len=*), parameter :: P_DUP = "ft_tmp_w3_dup88.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m_gqa, m_dup
    type(ft_kv_cache_t) :: kv_gqa, kv_dup
    type(ft_workspace_t) :: ws_gqa, ws_dup
    integer(int32) :: prompt(5)
    integer :: t

    call ft_gen_synthetic_llama_f32_gguf(P_GQA, 2, 32, 8, 4, 64, 32, .true., .false., st, &
                                         expand_kv_g=1)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen GQA 8:4"
    call ft_gen_synthetic_llama_f32_gguf(P_DUP, 2, 32, 8, 4, 64, 32, .true., .false., st, &
                                         expand_kv_g=2)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen DUP 8:8"

    call ft_model_load_f32(P_GQA, m_gqa, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load GQA"
    call ft_model_load_f32(P_DUP, m_dup, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load DUP"
    if (m_gqa%hp%n_kv_heads /= 4 .or. m_dup%hp%n_kv_heads /= 8) then
      error stop "FAIL: unexpected KV head counts"
    end if

    call ft_kv_cache_init(kv_gqa, m_gqa%hp%n_layers, m_gqa%hp%n_kv_heads, m_gqa%hp%d_head, m_gqa%hp%n_ctx, st)
    call ft_kv_cache_init(kv_dup, m_dup%hp%n_layers, m_dup%hp%n_kv_heads, m_dup%hp%d_head, m_dup%hp%n_ctx, st)
    call ft_workspace_init(ws_gqa, m_gqa%hp, st)
    call ft_workspace_init(ws_dup, m_dup%hp, st)

    prompt = [1_int32, 271_int32, 276_int32, 280_int32, 286_int32]
    do t = 1, 5
      call ft_forward_token_ref(m_gqa, kv_gqa, ws_gqa, prompt(t), t - 1, st)
      if (.not. ft_is_ok(st)) error stop "FAIL: forward GQA"
      call ft_forward_token_ref(m_dup, kv_dup, ws_dup, prompt(t), t - 1, st)
      if (.not. ft_is_ok(st)) error stop "FAIL: forward DUP"
      call assert_logits_identical(ws_gqa%logits, ws_dup%logits, "8:4 GQA vs 8:8 duplicated KV")
    end do

    call ft_workspace_free(ws_gqa)
    call ft_workspace_free(ws_dup)
    call ft_kv_cache_free(kv_gqa)
    call ft_kv_cache_free(kv_dup)
    call ft_model_free(m_gqa)
    call ft_model_free(m_dup)
    call remove_if_exists(P_GQA)
    call remove_if_exists(P_DUP)
  end subroutine test_gqa_8_4_vs_8_8_end_to_end

  !> Verify tied embeddings (no output.weight) match untied copy bit-for-bit.
  subroutine test_tied_vs_untied_embeddings()
    character(len=*), parameter :: P_TIED = "ft_tmp_w3_tied.gguf"
    character(len=*), parameter :: P_COPY = "ft_tmp_w3_copy.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m_tied, m_copy
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    integer(int32) :: prompt(3)

    call ft_gen_synthetic_llama_f32_gguf(P_TIED, 1, 16, 4, 2, 32, 16, .true., .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen tied"
    call ft_gen_synthetic_llama_f32_gguf(P_COPY, 1, 16, 4, 2, 32, 16, .true., .false., st, &
                                         copy_embd_to_out=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen untied copy"

    call ft_model_load_f32(P_TIED, m_tied, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load tied"
    call ft_model_load_f32(P_COPY, m_copy, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load untied copy"
    if (.not. m_tied%hp%tied_embeddings .or. m_copy%hp%tied_embeddings) then
      error stop "FAIL: tied_embeddings flag wrong"
    end if

    call ft_kv_cache_init(kv1, m_tied%hp%n_layers, m_tied%hp%n_kv_heads, m_tied%hp%d_head, m_tied%hp%n_ctx, st)
    call ft_kv_cache_init(kv2, m_copy%hp%n_layers, m_copy%hp%n_kv_heads, m_copy%hp%d_head, m_copy%hp%n_ctx, st)
    call ft_workspace_init(ws1, m_tied%hp, st)
    call ft_workspace_init(ws2, m_copy%hp, st)

    prompt = [1_int32, 271_int32, 276_int32]
    call ft_prefill_ref(m_tied, kv1, ws1, prompt, st)
    call ft_prefill_ref(m_copy, kv2, ws2, prompt, st)
    call assert_logits_identical(ws1%logits, ws2%logits, "tied vs untied-copy embeddings")

    call ft_workspace_free(ws1)
    call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1)
    call ft_kv_cache_free(kv2)
    call ft_model_free(m_tied)
    call ft_model_free(m_copy)
    call remove_if_exists(P_TIED)
    call remove_if_exists(P_COPY)
  end subroutine test_tied_vs_untied_embeddings

  !> Verify --dump-ops emits expected llama-eval-callback names and one-token trace is valid.
  subroutine test_dump_ops_and_trace()
    character(len=*), parameter :: P_MOD = "ft_tmp_w3_dump.gguf"
    character(len=*), parameter :: P_LOG = "ft_tmp_w3_ops.log"
    type(ft_status_t) :: st
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_token_trace_t) :: trace
    integer :: u, ios, n_ops
    logical :: saw_embd, saw_q, saw_swiglu, saw_out
    character(len=256) :: line

    call ft_gen_synthetic_llama_f32_gguf(P_MOD, 1, 16, 4, 2, 32, 16, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen dump model"
    call ft_model_load_f32(P_MOD, model, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load dump model"
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, model%hp%n_ctx, st)
    call ft_workspace_init(ws, model%hp, st)

    open (newunit=u, file=P_LOG, status="replace", action="write")
    call ft_forward_token_ref(model, kv, ws, 1_int32, 0, st, dump_unit=u, trace=trace)
    close (u)
    if (.not. ft_is_ok(st)) error stop "FAIL: forward with dump"

    if (.not. trace%valid) error stop "FAIL: trace not marked valid"
    if (.not. (trace%embd_l2 > 0.0_real64 .and. trace%l0_out_l2 > 0.0_real64 .and. &
               trace%final_norm_l2 > 0.0_real64)) then
      error stop "FAIL: trace norms must be positive"
    end if
    if (.not. (ieee_is_finite(trace%top1_logit) .and. ieee_is_finite(trace%top2_logit) .and. &
               trace%margin >= 0.0_real32)) then
      error stop "FAIL: trace logits/margin invalid"
    end if
    call ft_print_token_trace(trace, output_unit)

    saw_embd = .false.; saw_q = .false.; saw_swiglu = .false.; saw_out = .false.
    n_ops = 0
    open (newunit=u, file=P_LOG, status="old", action="read")
    do
      read (u, '(a)', iostat=ios) line
      if (ios /= 0) exit
      if (index(line, "OP ") == 1) n_ops = n_ops + 1
      if (index(line, "inp_embd") > 0) saw_embd = .true.
      if (index(line, "Qcur") > 0) saw_q = .true.
      if (index(line, "ffn_swiglu") > 0) saw_swiglu = .true.
      if (index(line, "result_output") > 0) saw_out = .true.
    end do
    close (u)
    if (n_ops < 15 .or. .not. (saw_embd .and. saw_q .and. saw_swiglu .and. saw_out)) then
      error stop "FAIL: --dump-ops missing expected op names"
    end if

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call remove_if_exists(P_MOD)
    call remove_if_exists(P_LOG)
  end subroutine test_dump_ops_and_trace

  !> Security and bounds checks: context overflow, out-of-range token IDs, bad GGUF metadata.
  subroutine test_security_and_limits()
    character(len=*), parameter :: P_MOD = "ft_tmp_w3_sec.gguf"
    character(len=*), parameter :: P_BAD = "ft_tmp_w3_bad.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: model, bad_model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer(int32), allocatable :: gen_ids(:)
    integer(int32) :: prompt(4), too_long(9)
    type(ft_byte_builder_t) :: b
    integer(int8) :: magic(4)

    call ft_gen_synthetic_llama_f32_gguf(P_MOD, 1, 16, 4, 2, 32, 8, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen sec model"
    call ft_model_load_f32(P_MOD, model, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: load sec model"
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, model%hp%n_ctx, st)
    call ft_workspace_init(ws, model%hp, st)

    ! 1. Out-of-range token IDs rejected cleanly
    call ft_forward_token_ref(model, kv, ws, -1_int32, 0, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: negative token_id must fail"
    call ft_forward_token_ref(model, kv, ws, int(model%hp%n_vocab, int32), 0, st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: token_id == n_vocab must fail"

    ! 2. Context overflow rejected with FT_ERR_LIMIT (no silent shift)
    call ft_forward_token_ref(model, kv, ws, 1_int32, model%hp%n_ctx, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: pos0 == n_ctx must return FT_ERR_LIMIT"
    call ft_forward_token_ref(model, kv, ws, 1_int32, -1, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: pos0 < 0 must return FT_ERR_LIMIT"

    too_long = 1_int32
    call ft_prefill_ref(model, kv, ws, too_long, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: prefill > n_ctx must return FT_ERR_LIMIT"

    prompt = 1_int32
    call ft_generate_greedy_ref(model, kv, ws, prompt, 5, gen_ids, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: prompt+max_new > n_ctx must return FT_ERR_LIMIT"
    call ft_generate_greedy_ref(model, kv, ws, prompt, huge(1), gen_ids, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: huge max_new overflow must return FT_ERR_LIMIT"

    ! 3. Unsupported architecture in GGUF rejected cleanly with FT_ERR_UNSUPPORTED
    call ft_buf_init(b, 4096_int64)
    magic = [int(iachar('G'), int8), int(iachar('G'), int8), &
             int(iachar('U'), int8), int(iachar('F'), int8)]
    call ft_buf_append_bytes(b, magic)
    call ft_buf_append_u32(b, 3_int64, .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_append_i64(b, 6_int64, .true.)
    call ft_buf_append_string(b, "general.architecture", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_string(b, "mamba99", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.model", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_string(b, "llama", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.tokens", .true.)
    call ft_buf_append_u32(b, 9_int64, .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_string(b, "<unk>", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.scores", .true.)
    call ft_buf_append_u32(b, 9_int64, .true.)
    call ft_buf_append_u32(b, 6_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_u32(b, 0_int64, .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.unknown_token_id", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_UINT32, int64), .true.)
    call ft_buf_append_u32(b, 0_int64, .true.)
    call ft_buf_append_string(b, "llama.context_length", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_UINT32, int64), .true.)
    call ft_buf_append_u32(b, 8_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, P_BAD, st)
    call ft_buf_free(b)

    call ft_model_load_f32(P_BAD, bad_model, st)
    if (st%code /= FT_ERR_UNSUPPORTED) error stop "FAIL: non-llama arch must return FT_ERR_UNSUPPORTED"
    call ft_model_free(bad_model)

    ! 4. Missing required metadata / tensors rejected with FT_ERR_FORMAT
    call ft_buf_init(b, 4096_int64)
    call ft_buf_append_bytes(b, magic)
    call ft_buf_append_u32(b, 3_int64, .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_append_i64(b, 5_int64, .true.)
    call ft_buf_append_string(b, "general.architecture", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_string(b, "llama", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.model", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_string(b, "llama", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.tokens", .true.)
    call ft_buf_append_u32(b, 9_int64, .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_string(b, "<unk>", .true.)
    call ft_buf_append_string(b, "tokenizer.ggml.scores", .true.)
    call ft_buf_append_u32(b, 9_int64, .true.)
    call ft_buf_append_u32(b, 6_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_u32(b, 0_int64, .true.)
    call ft_buf_append_string(b, "llama.context_length", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_UINT32, int64), .true.)
    call ft_buf_append_u32(b, 0_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, P_BAD, st)
    call ft_buf_free(b)

    call ft_model_load_f32(P_BAD, bad_model, st)
    if (st%code /= FT_ERR_FORMAT) error stop "FAIL: zero context_length must return FT_ERR_FORMAT"
    call ft_model_free(bad_model)

    ! Unused constant check avoidance via explicit assertion
    if (GGML_TYPE_F32 /= 0_int32) error stop "FAIL: GGML_TYPE_F32 constant"

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call remove_if_exists(P_MOD)
    call remove_if_exists(P_BAD)
  end subroutine test_security_and_limits

end program test_forward
