!> Offline Wave 2 unit and security test suite for ft_utf8 and ft_tokenizer
!> (Kernel K16, Issue #6): UTF-8 nibble table & strict validation, FNV-1a hash
!> table, SentencePiece equal-score tie-breaking, whitespace/empty/special/UTF-8
!> edge cases, invalid UTF-8 byte fallback, streaming boundary buffering, LE/BE
!> vocab loading, and bounds checks.
program test_tokenizer
  use, intrinsic :: iso_fortran_env, only: output_unit
  use ft_kinds, only: int32, int64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_FORMAT, &
                       FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG
  use ft_utf8, only: ft_utf8_len_nibble, ft_utf8_symbol_step, &
                     ft_utf8_decode_strict, ft_utf8_incomplete_tail
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, &
                     GGUF_TYPE_STRING
  use ft_tokenizer, only: ft_tokenizer_t, ft_detok_stream_t, &
                          ft_tokenizer_load_gguf, ft_tokenizer_free, &
                          ft_tokenizer_lookup, ft_tokenizer_token_text, &
                          ft_tokenizer_encode, ft_tokenizer_detokenize, &
                          ft_detok_stream_init, ft_detok_stream_push, &
                          ft_detok_stream_flush, ft_fnv1a_hash32
  use ft_fixture_gen, only: ft_byte_builder_t, ft_buf_init, ft_buf_free, &
                            ft_buf_append_bytes, ft_buf_append_u32, &
                            ft_buf_append_i64, ft_buf_append_string, &
                            ft_buf_pad_to, ft_buf_write_file, &
                            ft_gen_synthetic_spm_gguf
  implicit none

  call test_utf8_all_256_nibbles()
  call test_utf8_strict_cases()
  call test_fnv1a_golden()
  call test_spm_suite(.true.)
  call test_spm_suite(.false.)
  call test_tokenizer_error_paths()
  print '(a)', "test_tokenizer: all Wave 2 UTF-8 and SentencePiece checks passed"

contains

  subroutine delete_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete", iostat=ios)
    end if
  end subroutine delete_if_exists

  subroutine test_utf8_all_256_nibbles()
    integer(int32) :: b, expected, got

    do b = 0_int32, 255_int32
      if (b < 192_int32) then
        expected = 1_int32
      else if (b < 224_int32) then
        expected = 2_int32
      else if (b < 240_int32) then
        expected = 3_int32
      else
        expected = 4_int32
      end if
      got = ft_utf8_len_nibble(char(b))
      if (got /= expected) error stop "UTF-8 nibble table mismatch"
    end do

    ! Clamping at end of buffer
    if (ft_utf8_symbol_step(char(226) // char(150), 1) /= 2_int32) then
      error stop "UTF-8 symbol step failed to clamp truncated 3-byte prefix"
    end if
  end subroutine test_utf8_all_256_nibbles

  subroutine test_utf8_strict_cases()
    integer(int32) :: cp, step
    logical :: valid
    character(len=:), allocatable :: s

    ! Valid ASCII, 2-byte (U+00E9), 3-byte (U+2581), 4-byte (U+1F600)
    call ft_utf8_decode_strict("A", 1, cp, step, valid)
    if (.not. valid .or. cp /= 65_int32 .or. step /= 1_int32) error stop "ASCII failed"

    s = char(195) // char(169)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (.not. valid .or. cp /= 233_int32 .or. step /= 2_int32) error stop "2-byte failed"

    s = char(226) // char(150) // char(129)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (.not. valid .or. cp /= 9601_int32 .or. step /= 3_int32) error stop "3-byte failed"

    s = char(240) // char(159) // char(152) // char(128)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (.not. valid .or. cp /= 128512_int32 .or. step /= 4_int32) error stop "4-byte failed"

    ! Overlong C0 AF must be rejected
    s = char(192) // char(175)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (valid) error stop "overlong 2-byte must fail strict UTF-8"

    ! UTF-16 surrogate U+D800 (ED A0 80) must be rejected
    s = char(237) // char(160) // char(128)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (valid) error stop "surrogate U+D800 must fail strict UTF-8"

    ! Above U+10FFFF (F4 90 80 80) must be rejected
    s = char(244) // char(144) // char(128) // char(128)
    call ft_utf8_decode_strict(s, 1, cp, step, valid)
    if (valid) error stop "code point > U+10FFFF must fail strict UTF-8"

    ! Incomplete tail check
    if (ft_utf8_incomplete_tail("abc" // char(226) // char(156)) /= 2_int32) then
      error stop "incomplete 2-of-3 UTF-8 tail detection failed"
    end if
    if (ft_utf8_incomplete_tail("abc") /= 0_int32) then
      error stop "complete ASCII tail must return 0"
    end if
  end subroutine test_utf8_strict_cases

  subroutine test_fnv1a_golden()
    ! Standard FNV-1a 32-bit test vectors: "" = 0x811c9dc5, "foobar" = 0xbf9cf968
    if (ft_fnv1a_hash32("") /= 2166136261_int64) error stop "FNV-1a empty mismatch"
    if (ft_fnv1a_hash32("foobar") /= 3214735720_int64) error stop "FNV-1a foobar mismatch"
  end subroutine test_fnv1a_golden

  subroutine test_spm_suite(is_le)
    logical, intent(in) :: is_le
    character(len=*), parameter :: path = "test_spm_vocab.tmp"
    character(len=3), parameter :: SP = char(226) // char(150) // char(129)
    character(len=2), parameter :: E_ACUTE = char(195) // char(169)
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info
    type(ft_tokenizer_t) :: tok
    type(ft_detok_stream_t) :: ds
    integer(int32), allocatable :: ids(:)
    character(len=:), allocatable :: detok, piece, raw_tok, flush_tail
    integer :: i

    call ft_gen_synthetic_spm_gguf(path, is_le, status)
    if (.not. ft_is_ok(status)) error stop "failed generating synthetic SPM GGUF"
    call ft_gguf_inspect(path, info, status)
    if (.not. ft_is_ok(status)) error stop "failed inspecting synthetic SPM GGUF"
    call ft_tokenizer_load_gguf(info, tok, status)
    call ft_gguf_free(info)
    call delete_if_exists(path)
    if (.not. ft_is_ok(status)) error stop "failed loading SPM tokenizer"

    if (tok%vocab_size /= 287_int32) error stop "unexpected synthetic vocab size"
    if (ft_tokenizer_lookup(tok, "<0xFF>") /= 258_int32) error stop "byte token lookup failed"
    if (ft_tokenizer_lookup(tok, "nonexistent") /= -1_int32) error stop "missing lookup failed"

    ! 1. Normal sentence with BOS + print sample on LE run for CI visibility
    call ft_tokenizer_encode(tok, "hello world!", .true., .false., ids, status)
    if (.not. ft_is_ok(status)) error stop "encode hello world failed"
    call assert_ids(ids, [1_int32, 271_int32, 276_int32, 286_int32], "hello world!")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (.not. ft_is_ok(status) .or. detok /= "hello world!") then
      error stop "detokenize hello world mismatch"
    end if

    if (is_le) then
      write (output_unit, '(a)') "=============================================================================="
      write (output_unit, '(a)') "FORTRANSFORMER TOKENIZER (SentencePiece)"
      write (output_unit, '(a)') "=============================================================================="
      write (output_unit, '(a,i0,a,i0)') "  vocab_size     ", tok%vocab_size, &
        "   token_count=", size(ids)
      write (output_unit, '(a)') "  input          hello world!"
      write (output_unit, '(a,a)') "  detokenized    ", detok
      write (output_unit, '(a)') "------------------------------------------------------------------------------"
      write (output_unit, '(a)') "  pos       id   raw_piece"
      write (output_unit, '(a)') "------------------------------------------------------------------------------"
      do i = 1, size(ids)
        call ft_tokenizer_token_text(tok, ids(i), raw_tok, status)
        write (output_unit, '(1x,i4,1x,i8,3x,a)') i, ids(i), raw_tok
      end do
      write (output_unit, '(a)') "=============================================================================="
    end if

    ! 2. Equal-score tie rule: score("ab") == score("bc") == -1.0 -> left index wins ("ab")
    call ft_tokenizer_encode(tok, "abc", .false., .false., ids, status)
    if (.not. ft_is_ok(status)) error stop "encode tie case failed"
    call assert_ids(ids, [259_int32, 280_int32, 279_int32], "equal-score tie abc")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (.not. ft_is_ok(status) .or. detok /= "abc") error stop "detok abc failed"

    ! 3. Empty string with and without BOS
    call ft_tokenizer_encode(tok, "", .true., .false., ids, status)
    call assert_ids(ids, [1_int32], "empty with BOS")
    call ft_tokenizer_encode(tok, "", .false., .false., ids, status)
    if (size(ids) /= 0) error stop "empty without BOS must yield 0 tokens"
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (len(detok) /= 0) error stop "detok empty must be empty"

    ! 4. Leading, trailing and repeated spaces
    call ft_tokenizer_encode(tok, " hello  world ", .false., .false., ids, status)
    call assert_ids(ids, [259_int32, 271_int32, 259_int32, 276_int32, 259_int32], "spaces")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (.not. ft_is_ok(status) .or. detok /= " hello  world ") error stop "spaces round-trip"

    ! Text that follows other text keeps its first space.
    call ft_tokenizer_encode(tok, "abc", .false., .false., ids, status)
    call ft_tokenizer_detokenize(tok, ids, detok, status, continuation=.true.)
    if (.not. ft_is_ok(status) .or. detok /= " abc" .or. len(detok) /= 4) error stop "continuation lost its space"

    ! 5. Literal U+2581 maps to space on detok
    call ft_tokenizer_encode(tok, SP, .false., .false., ids, status)
    call assert_ids(ids, [259_int32, 259_int32], "literal U+2581")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (.not. ft_is_ok(status) .or. detok /= " ") error stop "literal U+2581 detok"

    ! 6. Multi-byte UTF-8 token ("é" = C3 A9)
    call ft_tokenizer_encode(tok, E_ACUTE, .false., .false., ids, status)
    call assert_ids(ids, [284_int32], "UTF-8 e-acute")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (.not. ft_is_ok(status) .or. detok /= E_ACUTE) error stop "UTF-8 e-acute detok"

    ! 7. Invalid UTF-8 byte fallback: overlong C0 AF, truncated E2 96, lone 80
    call ft_tokenizer_encode(tok, char(192) // char(175), .false., .false., ids, status)
    call assert_ids(ids, [259_int32, 195_int32, 178_int32], "overlong C0 AF fallback")
    call ft_tokenizer_detokenize(tok, ids, detok, status)
    if (detok /= char(192) // char(175)) error stop "overlong byte detok mismatch"

    call ft_tokenizer_encode(tok, char(226) // char(150), .false., .false., ids, status)
    call assert_ids(ids, [259_int32, 229_int32, 153_int32], "truncated E2 96 fallback")

    call ft_tokenizer_encode(tok, char(128), .false., .false., ids, status)
    call assert_ids(ids, [259_int32, 131_int32], "lone continuation 80 fallback")

    ! 8. Special token partitioning
    call ft_tokenizer_encode(tok, "<|sys|>hello", .true., .true., ids, status)
    call assert_ids(ids, [1_int32, 285_int32, 271_int32], "special token partition")
    call ft_tokenizer_detokenize(tok, ids, detok, status, include_special=.false.)
    if (detok /= "hello") error stop "detok excluding special failed"
    call ft_tokenizer_detokenize(tok, ids, detok, status, include_special=.true.)
    if (detok /= "<s><|sys|> hello") error stop "detok including special failed"

    ! 9. Streaming detokenizer buffers incomplete UTF-8 across byte tokens (U+2713 = E2 9C 93)
    call ft_detok_stream_init(ds, .false.)
    call ft_detok_stream_push(tok, ds, 3_int32 + 226_int32, piece, status)
    if (.not. ft_is_ok(status) .or. len(piece) /= 0) error stop "must buffer 1/3 UTF-8"
    call ft_detok_stream_push(tok, ds, 3_int32 + 156_int32, piece, status)
    if (.not. ft_is_ok(status) .or. len(piece) /= 0) error stop "must buffer 2/3 UTF-8"
    call ft_detok_stream_push(tok, ds, 3_int32 + 147_int32, piece, status)
    if (.not. ft_is_ok(status) .or. piece /= char(226) // char(156) // char(147)) then
      error stop "must emit complete 3-byte UTF-8 sequence"
    end if
    call ft_detok_stream_flush(ds, flush_tail)
    if (len(flush_tail) /= 0) error stop "stream buffer should be empty after complete glyph"

    ! 10. Out-of-range token IDs rejected cleanly
    call ft_tokenizer_detokenize(tok, [-1_int32], detok, status)
    if (status%code /= FT_ERR_INVALID_ARG) error stop "negative ID must fail"
    call ft_tokenizer_detokenize(tok, [tok%vocab_size], detok, status)
    if (status%code /= FT_ERR_INVALID_ARG) error stop "vocab_size ID must fail"

    call ft_tokenizer_free(tok)
  end subroutine test_spm_suite

  subroutine test_tokenizer_error_paths()
    character(len=*), parameter :: path = "test_tok_err.tmp"
    type(ft_byte_builder_t) :: b
    type(ft_gguf_info_t) :: info
    type(ft_tokenizer_t) :: tok
    type(ft_status_t) :: status

    ! Unsupported tokenizer.ggml.model = "wordpiece" -> FT_ERR_UNSUPPORTED
    call write_min_kv_gguf(b, path, "tokenizer.ggml.model", "wordpiece", status)
    call ft_gguf_inspect(path, info, status)
    if (.not. ft_is_ok(status)) error stop "inspect wordpiece stub failed"
    call ft_tokenizer_load_gguf(info, tok, status)
    call ft_gguf_free(info)
    call delete_if_exists(path)
    if (status%code /= FT_ERR_UNSUPPORTED) error stop "wordpiece model must return UNSUPPORTED"

    ! Missing tokenizer.ggml.tokens -> FT_ERR_FORMAT
    call write_min_kv_gguf(b, path, "tokenizer.ggml.model", "llama", status)
    call ft_gguf_inspect(path, info, status)
    if (.not. ft_is_ok(status)) error stop "inspect missing-tokens stub failed"
    call ft_tokenizer_load_gguf(info, tok, status)
    call ft_gguf_free(info)
    call delete_if_exists(path)
    if (status%code /= FT_ERR_FORMAT) error stop "missing tokens must return FORMAT"
  end subroutine test_tokenizer_error_paths

  subroutine write_min_kv_gguf(b, path, key, val, status)
    use ft_kinds, only: int8
    type(ft_byte_builder_t), intent(out) :: b
    character(len=*), intent(in) :: path, key, val
    type(ft_status_t), intent(out) :: status
    integer(int8), parameter :: magic(4) = [71_int8, 71_int8, 85_int8, 70_int8]

    call ft_buf_init(b)
    call ft_buf_append_bytes(b, magic)
    call ft_buf_append_u32(b, 3_int64, .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_string(b, key, .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_STRING, int64), .true.)
    call ft_buf_append_string(b, val, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) error stop "failed writing stub GGUF"
  end subroutine write_min_kv_gguf

  subroutine assert_ids(got, expected, label)
    integer(int32), intent(in) :: got(:), expected(:)
    character(len=*), intent(in) :: label

    if (size(got) /= size(expected)) error stop "token count mismatch for: " // label
    if (any(got /= expected)) error stop "token ID mismatch for: " // label
  end subroutine assert_ids

end program test_tokenizer
