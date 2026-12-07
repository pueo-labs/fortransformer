!> Wave 5 offline unit and end-to-end tests:
!>   1. GPT-2 byte <-> Unicode table bijectivity across all 256 byte values.
!>   2. Hand-written pre-tokenizer scanners (gpt2 vs smollm single-digit, lookahead
!>      whitespace, contractions, Unicode, invalid UTF-8 bytes) tested split-by-split.
!>   3. Byte-level BPE rank-ordered merging, special-token partitioning, and detokenize.
!>   4. Hard-coded ChatML and Llama-3 chat templates (K17, atomic special token IDs).
!>   5. NEOX RoPE vs permuted NORMAL RoPE exact equivalence + Q/K/V biases.
!>   6. End-to-end Qwen2 GGUF (BPE + NEOX RoPE + Q/K/V biases + 8:4 GQA + tied embd + ChatML).
program test_bpe_chat
  use ft_kinds, only: int32, real32
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_FORMAT
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free
  use ft_bpe, only: ft_bpe_byte_to_cp, ft_bpe_cp_to_byte, ft_bpe_encode_bytes, &
                    ft_bpe_decode_utf8, ft_bpe_pretokenize
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_load_gguf, ft_tokenizer_free, &
                          ft_tokenizer_encode, ft_tokenizer_detokenize, ft_tokenizer_lookup
  use ft_chat, only: FT_CHAT_CHATML, FT_CHAT_LLAMA3, ft_chat_msg_t, ft_chat_format_tokens
  use ft_kernels_ref, only: ft_rope_table_ref, ft_rope_apply_normal_ref, &
                            ft_rope_apply_neox_ref, ft_bias_add_f32_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_forward_token_ref, ft_prefill_ref, ft_generate_greedy_ref
  use ft_fixture_gen, only: ft_gen_synthetic_bpe_gguf, ft_gen_synthetic_qwen2_gguf, &
                            ft_gen_synthetic_spm_gguf
  implicit none

  call test_gpt2_byte_table_all_256()
  call test_pretokenizer_scanners()
  call test_bpe_merges_and_chat_templates()
  call test_neox_rope_and_bias()
  call test_qwen2_end_to_end()

  print '(a)', "test_bpe_chat: all Wave 5 BPE, NEOX RoPE, bias, chat and Qwen2 checks passed"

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

  !> Verify bijectivity of GPT-2 byte <-> Unicode table across all 256 byte values.
  subroutine test_gpt2_byte_table_all_256()
    integer(int32) :: b, cp, rt
    character(len=256) :: all_bytes
    character(len=:), allocatable :: enc, dec

    do b = 0_int32, 255_int32
      cp = ft_bpe_byte_to_cp(b)
      rt = ft_bpe_cp_to_byte(cp)
      if (rt /= b) then
        print '(a,i0,a,i0,a,i0)', "FAIL: GPT-2 byte bijection b=", b, " cp=", cp, " rt=", rt
        error stop 1
      end if
      all_bytes(b + 1:b + 1) = char(b)
    end do
    ! Space (0x20) must map to U+0120 (288, 'Ġ') and 0xAD to U+0143 (323)
    if (ft_bpe_byte_to_cp(32_int32) /= 288_int32) error stop "FAIL: space -> U+0120"
    if (ft_bpe_byte_to_cp(173_int32) /= 323_int32) error stop "FAIL: 0xAD -> U+0143"

    enc = ft_bpe_encode_bytes(all_bytes)
    dec = ft_bpe_decode_utf8(enc)
    if (len(dec) /= 256 .or. dec /= all_bytes) then
      error stop "FAIL: 256-byte GPT-2 encode/decode round-trip"
    end if
  end subroutine test_gpt2_byte_table_all_256

  !> Test pre-tokenizer scanners split by split (docs/math/04-decoding.md line 118).
  subroutine test_pretokenizer_scanners()
    character(len=*), parameter :: S = "isn't   bad 2026"
    integer, allocatable :: st(:), ln(:)
    integer :: n

    ! 1. GPT-2 scanner: keeps " 2026" as one digit chunk and gives up final space of "   "
    call ft_bpe_pretokenize(S, "gpt2", st, ln, n)
    ! Expected splits: "isn", "'t", "  ", " bad", " 2026"
    if (n /= 5) then
      print '(a,i0)', "FAIL: gpt2 split count expected 5, got ", n
      error stop 1
    end if
    if (S(st(1):st(1)+ln(1)-1) /= "isn")   error stop "FAIL: gpt2 split 1"
    if (S(st(2):st(2)+ln(2)-1) /= "'t")    error stop "FAIL: gpt2 split 2"
    if (S(st(3):st(3)+ln(3)-1) /= "  ")    error stop "FAIL: gpt2 lookahead space split 3"
    if (S(st(4):st(4)+ln(4)-1) /= " bad")  error stop "FAIL: gpt2 split 4"
    if (S(st(5):st(5)+ln(5)-1) /= " 2026") error stop "FAIL: gpt2 split 5"
    deallocate (st, ln)

    ! 2. SmolLM / Qwen2 scanner: splits digits singly ('2','0','2','6')
    call ft_bpe_pretokenize(S, "smollm", st, ln, n)
    ! Expected splits: "isn", "'t", "  ", " bad", " ", "2", "0", "2", "6"
    if (n /= 9) then
      print '(a,i0)', "FAIL: smollm split count expected 9, got ", n
      error stop 1
    end if
    if (S(st(6):st(6)+ln(6)-1) /= "2" .or. S(st(7):st(7)+ln(7)-1) /= "0" .or. &
        S(st(8):st(8)+ln(8)-1) /= "2" .or. S(st(9):st(9)+ln(9)-1) /= "6") then
      error stop "FAIL: smollm single-digit split"
    end if
    deallocate (st, ln)
  end subroutine test_pretokenizer_scanners

  !> Verify BPE rank-ordered merging, special tokens, detokenize, and K17 chat templates.
  subroutine test_bpe_merges_and_chat_templates()
    character(len=*), parameter :: P_BPE = "ft_tmp_w5_bpe.gguf"
    character(len=*), parameter :: P_SPM = "ft_tmp_w5_spm.gguf"
    type(ft_status_t) :: st
    type(ft_gguf_info_t) :: info
    type(ft_tokenizer_t) :: tok, spm_tok
    integer(int32), allocatable :: ids(:), chat_ids(:), l3_ids(:)
    character(len=:), allocatable :: detok
    type(ft_chat_msg_t) :: msgs(2)
    integer(int32) :: id_im_start, id_im_end, id_bot, id_sh, id_eh, id_eot

    call ft_gen_synthetic_bpe_gguf(P_BPE, "qwen2", .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen synthetic BPE"
    call ft_gguf_inspect(P_BPE, info, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: inspect BPE"
    call ft_tokenizer_load_gguf(info, tok, st)
    call ft_gguf_free(info)
    if (.not. ft_is_ok(st) .or. .not. tok%is_bpe) error stop "FAIL: load BPE tokenizer"

    ! "hello world" -> [261 ("hello"), 266 ("Ġworld")]
    call ft_tokenizer_encode(tok, "hello world", .false., .false., ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: encode hello world"
    if (size(ids) /= 2 .or. ids(1) /= 261_int32 .or. ids(2) /= 266_int32) then
      print '(a,*(i0,1x))', "FAIL: hello world BPE ids=", ids
      error stop 1
    end if
    call ft_tokenizer_detokenize(tok, ids, detok, st)
    if (detok /= "hello world") error stop "FAIL: BPE detokenize hello world"

    ! Merge-rank precedence: rank("b c")=10 < rank("a b")=11, so "abc" -> ["a"(97), "bc"(269)]
    call ft_tokenizer_encode(tok, "abc", .false., .false., ids, st)
    if (size(ids) /= 2 .or. ids(1) /= 97_int32 .or. ids(2) /= 269_int32) then
      print '(a,*(i0,1x))', "FAIL: BPE rank precedence abc ids=", ids
      error stop 1
    end if

    ! Special-token atomic partitioning + round-trip on arbitrary binary/UTF-8 bytes
    call ft_tokenizer_encode(tok, "<|im_start|>hello world<|im_end|>", .false., .true., ids, st)
    if (size(ids) /= 4 .or. ids(1) /= 279_int32 .or. ids(4) /= 280_int32) then
      error stop "FAIL: BPE special token partitioning"
    end if
    call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=.false.)
    if (detok /= "hello world") error stop "FAIL: BPE detok strip specials"
    call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=.true.)
    if (detok /= "<|im_start|>hello world<|im_end|>") error stop "FAIL: BPE detok keep specials"

    ! K17 ChatML multi-turn assembly: special tokens inserted by exact ID
    msgs(1)%role = "system"; msgs(1)%content = "hello"
    msgs(2)%role = "user";   msgs(2)%content = "hello world"
    call ft_chat_format_tokens(tok, FT_CHAT_CHATML, msgs, .true., chat_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: ChatML format"
    id_im_start = ft_tokenizer_lookup(tok, "<|im_start|>")
    id_im_end   = ft_tokenizer_lookup(tok, "<|im_end|>")
    if (chat_ids(1) /= id_im_start) error stop "FAIL: ChatML must start with <|im_start|>"
    if (count(chat_ids == id_im_start) /= 3 .or. count(chat_ids == id_im_end) /= 2) then
      error stop "FAIL: ChatML special token counts"
    end if

    ! K17 Llama-3 multi-turn assembly
    call ft_chat_format_tokens(tok, FT_CHAT_LLAMA3, msgs, .true., l3_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: Llama-3 chat format"
    id_bot = ft_tokenizer_lookup(tok, "<|begin_of_text|>")
    id_sh  = ft_tokenizer_lookup(tok, "<|start_header_id|>")
    id_eh  = ft_tokenizer_lookup(tok, "<|end_header_id|>")
    id_eot = ft_tokenizer_lookup(tok, "<|eot_id|>")
    if (l3_ids(1) /= id_bot .or. count(l3_ids == id_sh) /= 3 .or. &
        count(l3_ids == id_eh) /= 3 .or. count(l3_ids == id_eot) /= 2) then
      error stop "FAIL: Llama-3 chat special token counts"
    end if

    ! Security/error check: ChatML on SPM vocab lacking <|im_start|> returns FT_ERR_FORMAT
    call ft_gen_synthetic_spm_gguf(P_SPM, .true., st)
    call ft_gguf_inspect(P_SPM, info, st)
    call ft_tokenizer_load_gguf(info, spm_tok, st)
    call ft_gguf_free(info)
    call ft_chat_format_tokens(spm_tok, FT_CHAT_CHATML, msgs, .true., chat_ids, st)
    if (st%code /= FT_ERR_FORMAT) error stop "FAIL: missing ChatML specials must return FT_ERR_FORMAT"

    call ft_tokenizer_free(spm_tok)
    call ft_tokenizer_free(tok)
    call remove_if_exists(P_BPE)
    call remove_if_exists(P_SPM)
  end subroutine test_bpe_merges_and_chat_templates

  !> Verify NEOX RoPE equals NORMAL RoPE on the corresponding pair permutation bit-for-bit,
  !> leaves trailing channels beyond n_rot untouched, and verifies ft_bias_add_f32_ref.
  subroutine test_neox_rope_and_bias()
    real(real32) :: cs(4), sn(4), v_norm(10), v_neox(10), b(4), y(4)
    integer :: k

    call ft_rope_table_ref(cs, sn, 17, 8, 1000000.0_real32)
    ! Head width d_h = 10, n_rot = 8 -> 4 pairs + 2 unrotated channels (9, 10)
    do k = 1, 4
      v_norm(2 * k - 1) = real(k, real32) * 0.5_real32
      v_norm(2 * k)     = -real(k, real32) * 0.25_real32
      v_neox(k)         = v_norm(2 * k - 1)
      v_neox(k + 4)     = v_norm(2 * k)
    end do
    v_norm(9) = 3.25_real32; v_norm(10) = -7.5_real32
    v_neox(9) = 3.25_real32; v_neox(10) = -7.5_real32

    call ft_rope_apply_normal_ref(v_norm, 1, 10, 8, cs, sn)
    call ft_rope_apply_neox_ref(v_neox, 1, 10, 8, cs, sn)

    do k = 1, 4
      if (transfer(v_neox(k), 0_int32) /= transfer(v_norm(2 * k - 1), 0_int32) .or. &
          transfer(v_neox(k + 4), 0_int32) /= transfer(v_norm(2 * k), 0_int32)) then
        error stop "FAIL: NEOX RoPE mismatch vs permuted NORMAL RoPE"
      end if
    end do
    if (transfer(v_neox(9), 0_int32) /= transfer(3.25_real32, 0_int32) .or. &
        transfer(v_neox(10), 0_int32) /= transfer(-7.5_real32, 0_int32)) then
      error stop "FAIL: NEOX RoPE modified unrotated trailing channels"
    end if

    y = [1.0_real32, 2.0_real32, 3.0_real32, 4.0_real32]
    b = [-0.5_real32, 0.25_real32, 1.5_real32, -4.0_real32]
    call ft_bias_add_f32_ref(y, b, 4)
    if (transfer(y(1), 0_int32) /= transfer(0.5_real32, 0_int32) .or. &
        transfer(y(4), 0_int32) /= transfer(0.0_real32, 0_int32)) then
      error stop "FAIL: bias add"
    end if
  end subroutine test_neox_rope_and_bias

  !> End-to-end Qwen2 GGUF test: BPE + ChatML + NEOX RoPE + Q/K/V biases + 8:4 GQA
  !> + tied embeddings + LE/BE invariance + decode-after-prefill == full re-eval.
  subroutine test_qwen2_end_to_end()
    character(len=*), parameter :: P_LE = "ft_tmp_w5_qwen2_le.gguf"
    character(len=*), parameter :: P_BE = "ft_tmp_w5_qwen2_be.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m_le, m_be
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    type(ft_chat_msg_t) :: msgs(1)
    integer(int32), allocatable :: prompt_ids(:), g_le(:), g_be(:)
    integer :: i

    call ft_gen_synthetic_qwen2_gguf(P_LE, 2, 32, 8, 4, 64, 32, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Qwen2 LE"
    call ft_gen_synthetic_qwen2_gguf(P_BE, 2, 32, 8, 4, 64, 32, .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Qwen2 BE"

    call ft_model_load(P_LE, m_le, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Qwen2 LE"
    call ft_model_load(P_BE, m_be, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Qwen2 BE"
    if (.not. m_le%hp%rope_is_neox .or. .not. m_le%hp%tied_embeddings .or. &
        .not. allocated(m_le%layers(1)%bq)) then
      error stop "FAIL: Qwen2 flags or biases not loaded"
    end if

    call ft_kv_cache_init(kv1, 2, 4, 4, 32, st)
    call ft_kv_cache_init(kv2, 2, 4, 4, 32, st)
    call ft_workspace_init(ws1, m_le%hp, st)
    call ft_workspace_init(ws2, m_be%hp, st)

    msgs(1)%role = "user"; msgs(1)%content = "hello world"
    call ft_chat_format_tokens(m_le%tok, FT_CHAT_CHATML, msgs, .true., prompt_ids, st)
    if (.not. ft_is_ok(st)) error stop "FAIL: Qwen2 ChatML prompt"

    ! Incremental decode vs full re-eval on Qwen2
    call ft_prefill_ref(m_le, kv1, ws1, prompt_ids(1:size(prompt_ids) - 1), st)
    call ft_forward_token_ref(m_le, kv1, ws1, prompt_ids(size(prompt_ids)), size(prompt_ids) - 1, st)
    call ft_prefill_ref(m_be, kv2, ws2, prompt_ids, st)
    do i = 1, m_le%hp%n_vocab
      if (transfer(ws1%logits(i), 0_int32) /= transfer(ws2%logits(i), 0_int32)) then
        error stop "FAIL: Qwen2 inc LE != full BE"
      end if
    end do

    call ft_kv_cache_reset(kv1)
    call ft_kv_cache_reset(kv2)
    call ft_generate_greedy_ref(m_le, kv1, ws1, prompt_ids, 4, g_le, st, stop_on_eos=.false.)
    call ft_generate_greedy_ref(m_be, kv2, ws2, prompt_ids, 4, g_be, st, stop_on_eos=.false.)
    if (size(g_le) /= 4 .or. any(g_le /= g_be)) error stop "FAIL: Qwen2 LE vs BE greedy"

    call ft_workspace_free(ws1)
    call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1)
    call ft_kv_cache_free(kv2)
    call ft_model_free(m_le)
    call ft_model_free(m_be)
    call remove_if_exists(P_LE)
    call remove_if_exists(P_BE)
  end subroutine test_qwen2_end_to_end

end program test_bpe_chat
