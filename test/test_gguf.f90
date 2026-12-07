!> Offline Wave 1 GGUF v3 inspector and adversarial security test suite.
!> Tests: LE/BE all 13 metadata types, exact file-size accounting, split shards,
!> truncation at every byte boundary, and 18+ malformed/security attack vectors.
program test_gguf
  use ft_kinds, only: int8, int32, int64, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_IO, FT_ERR_TRUNCATED, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_LIMIT
  use ft_bytes, only: ft_encode_i64
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_split_t, ft_gguf_inspect, &
                     ft_gguf_inspect_split, ft_gguf_free, ft_gguf_split_free, &
                     ft_gguf_find_kv, ft_gguf_get_string, ft_gguf_get_int64, &
                     ft_gguf_get_real64, ft_gguf_get_array_len, &
                     ft_gguf_print_info, GGUF_TYPE_UINT8, GGUF_TYPE_UINT32, &
                     GGUF_TYPE_BOOL, GGUF_TYPE_ARRAY, GGML_TYPE_F32, &
                     GGML_TYPE_Q4_0
  use ft_fixture_gen, only: ft_byte_builder_t, ft_buf_init, ft_buf_free, &
                            ft_buf_append_byte, ft_buf_append_bytes, &
                            ft_buf_append_u16, ft_buf_append_u32, &
                            ft_buf_append_i32, ft_buf_append_i64, &
                            ft_buf_append_string, ft_buf_pad_to, &
                            ft_buf_write_file, ft_gen_synthetic_gguf_all_types, &
                            ft_gen_synthetic_gguf_tight, &
                            ft_gen_synthetic_split_pair, &
                            ft_fixture_truncate_file, ft_fixture_patch_file
  use ft_terminal_svg, only: ft_xml_escape, ft_write_terminal_svg
  implicit none

  call test_all_types_fixture(.true., 64_int64)
  call test_all_types_fixture(.false., 64_int64)
  call test_minimal_empty_gguf()
  call test_tight_accounting(.true.)
  call test_tight_accounting(.false.)
  call test_split_fixtures(.true.)
  call test_split_fixtures(.false.)
  call test_split_duplicate_tensor_rejected()
  call test_every_byte_truncation()
  call test_adversarial_mutations()
  call test_nonexistent_file()
  call test_terminal_svg_renderer()
  print '(a)', "test_gguf: all Wave 1 format and security checks passed"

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

  subroutine test_all_types_fixture(is_le, alignment)
    logical, intent(in) :: is_le
    integer(int64), intent(in) :: alignment
    character(len=*), parameter :: path = "test_gguf_all_types.tmp"
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info
    character(len=:), allocatable :: sval
    integer(int64) :: ival, alen, idx
    real(real64) :: rval
    logical :: found

    call ft_gen_synthetic_gguf_all_types(path, is_le, alignment, status)
    if (.not. ft_is_ok(status)) error stop "failed to generate all-types fixture"

    call ft_gguf_inspect(path, info, status)
    call delete_if_exists(path)
    if (.not. ft_is_ok(status)) error stop "inspect failed on valid all-types fixture"

    if (info%version /= 3_int32) error stop "wrong GGUF version"
    if (info%is_little_endian .neqv. is_le) error stop "wrong detected byte order"
    if (info%alignment /= alignment) error stop "wrong general.alignment"
    if (info%kv_count /= 19_int64) error stop "wrong kv_count"
    if (info%tensor_count /= 3_int64) error stop "wrong tensor_count"

    call ft_gguf_get_string(info, "general.architecture", sval, found)
    if (.not. found .or. sval /= "llama") error stop "wrong architecture"

    call ft_gguf_get_int64(info, "test.u8", ival, found)
    if (.not. found .or. ival /= 200_int64) error stop "wrong u8 metadata"
    call ft_gguf_get_int64(info, "test.i8", ival, found)
    if (.not. found .or. ival /= -42_int64) error stop "wrong i8 metadata"
    call ft_gguf_get_int64(info, "test.u16", ival, found)
    if (.not. found .or. ival /= 50000_int64) error stop "wrong u16 metadata"
    call ft_gguf_get_int64(info, "test.i16", ival, found)
    if (.not. found .or. ival /= -12345_int64) error stop "wrong i16 metadata"
    call ft_gguf_get_int64(info, "test.u32", ival, found)
    if (.not. found .or. ival /= 3000000000_int64) error stop "wrong u32 metadata"
    call ft_gguf_get_int64(info, "test.i32", ival, found)
    if (.not. found .or. ival /= -123456789_int64) error stop "wrong i32 metadata"
    call ft_gguf_get_int64(info, "test.u64", ival, found)
    if (.not. found .or. ival /= 1234567890123_int64) error stop "wrong u64 metadata"
    call ft_gguf_get_int64(info, "test.i64", ival, found)
    if (.not. found .or. ival /= -9876543210123_int64) error stop "wrong i64 metadata"

    call ft_gguf_get_real64(info, "test.f64", rval, found)
    if (.not. found .or. abs(rval - 3.141592653589793_real64) > 1.0e-15_real64) then
      error stop "wrong f64 metadata"
    end if

    idx = ft_gguf_find_kv(info, "tokenizer.ggml.add_bos_token")
    if (idx == 0_int64 .or. .not. info%kvs(idx)%b_val) error stop "wrong bool metadata"

    call ft_gguf_get_array_len(info, "tokenizer.ggml.tokens", alen, found)
    if (.not. found .or. alen /= 3_int64) error stop "wrong string array length"
    call ft_gguf_get_array_len(info, "tokenizer.ggml.scores", alen, found)
    if (.not. found .or. alen /= 3_int64) error stop "wrong f32 array length"
    call ft_gguf_get_array_len(info, "test.bool_arr", alen, found)
    if (.not. found .or. alen /= 2_int64) error stop "wrong bool array length"

    ! Verify asymmetric tensor dimensions stay in file/ggml order ne[0] = 5, ne[1] = 3
    if (info%tensors(1)%name /= "attn_k.weight") error stop "wrong tensor 1 name"
    if (info%tensors(1)%n_dims /= 2_int32) error stop "wrong tensor 1 n_dims"
    if (info%tensors(1)%dims(1) /= 5_int64 .or. info%tensors(1)%dims(2) /= 3_int64) then
      error stop "asymmetric tensor dims reversed"
    end if
    if (info%tensors(1)%n_bytes /= 60_int64) error stop "wrong F32 tensor bytes"
    if (info%tensors(2)%n_bytes /= 68_int64) error stop "wrong Q8_0 tensor bytes"
    if (info%tensors(3)%n_bytes /= 54_int64) error stop "wrong Q4_0 tensor bytes"

    ! Exercise 80-column formatter to output_unit on the LE run for CI logs
    block
      use, intrinsic :: iso_fortran_env, only: output_unit
      integer :: u, ios
      if (is_le) then
        call ft_gguf_print_info(info, output_unit)
      else
        open (newunit=u, status="scratch", action="readwrite", iostat=ios)
        if (ios /= 0) error stop "cannot open scratch unit for formatter test"
        call ft_gguf_print_info(info, u)
        close (u)
      end if
    end block

    call ft_gguf_free(info)
  end subroutine test_all_types_fixture

  subroutine test_minimal_empty_gguf()
    character(len=*), parameter :: path = "test_gguf_empty.tmp"
    type(ft_byte_builder_t) :: b
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info

    call ft_buf_init(b)
    call append_raw_hdr(b, 0_int64, 0_int64)
    call ft_buf_pad_to(b, 32_int64)
    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) error stop "failed writing minimal empty GGUF"

    call ft_gguf_inspect(path, info, status)
    call delete_if_exists(path)
    if (.not. ft_is_ok(status)) error stop "minimal 0-KV 0-tensor GGUF failed"
    if (info%kv_count /= 0_int64 .or. info%tensor_count /= 0_int64) then
      error stop "minimal GGUF counts mismatch"
    end if
    call ft_gguf_free(info)
  end subroutine test_minimal_empty_gguf

  subroutine test_tight_accounting(is_le)
    logical, intent(in) :: is_le
    character(len=*), parameter :: path = "test_gguf_tight.tmp"
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info

    call ft_gen_synthetic_gguf_tight(path, is_le, status)
    if (.not. ft_is_ok(status)) error stop "failed to generate tight fixture"

    call ft_gguf_inspect(path, info, status)
    call delete_if_exists(path)
    if (.not. ft_is_ok(status)) error stop "inspect failed on tight fixture"

    if (info%data_offset + info%total_tensor_bytes /= info%file_size) then
      error stop "file-size accounting identity failed"
    end if
    call ft_gguf_free(info)
  end subroutine test_tight_accounting

  subroutine test_split_fixtures(is_le)
    logical, intent(in) :: is_le
    character(len=*), parameter :: prefix = "test_gguf_split"
    character(len=*), parameter :: p1 = "test_gguf_split-00001-of-00002.gguf"
    character(len=*), parameter :: p2 = "test_gguf_split-00002-of-00002.gguf"
    type(ft_status_t) :: status
    type(ft_gguf_split_t) :: sp

    call ft_gen_synthetic_split_pair(prefix, is_le, status)
    if (.not. ft_is_ok(status)) error stop "failed to generate split pair"

    call ft_gguf_inspect_split(p1, sp, status)
    call delete_if_exists(p1)
    call delete_if_exists(p2)
    if (.not. ft_is_ok(status)) error stop "inspect_split failed on valid split pair"

    if (sp%shard_count /= 2_int64) error stop "wrong split shard count"
    if (sp%total_tensors /= 3_int64) error stop "wrong total split tensors"
    if (sp%shards(1)%split_no /= 0_int64 .or. sp%shards(2)%split_no /= 1_int64) then
      error stop "wrong split_no values"
    end if
    call ft_gguf_split_free(sp)
  end subroutine test_split_fixtures

  subroutine test_split_duplicate_tensor_rejected()
    character(len=*), parameter :: p1 = "test_dup_split-00001-of-00002.gguf"
    character(len=*), parameter :: p2 = "test_dup_split-00002-of-00002.gguf"
    type(ft_byte_builder_t) :: b
    type(ft_status_t) :: status
    type(ft_gguf_split_t) :: sp

    ! Both shards declare the same tensor name "dup.w"
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 3_int64)
    call ft_buf_append_string(b, "split.no", .true.)
    call ft_buf_append_u32(b, 2_int64, .true.)
    call ft_buf_append_u16(b, 0_int32, .true.)
    call ft_buf_append_string(b, "split.count", .true.)
    call ft_buf_append_u32(b, 2_int64, .true.)
    call ft_buf_append_u16(b, 2_int32, .true.)
    call ft_buf_append_string(b, "split.tensors.count", .true.)
    call ft_buf_append_u32(b, 5_int64, .true.)
    call ft_buf_append_i32(b, 2_int32, .true.)
    call ft_buf_append_string(b, "dup.w", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 8_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call append_zeros(b, 32_int64)
    call ft_buf_write_file(b, p1, status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) error stop "failed writing dup split shard 1"

    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 3_int64)
    call ft_buf_append_string(b, "split.no", .true.)
    call ft_buf_append_u32(b, 2_int64, .true.)
    call ft_buf_append_u16(b, 1_int32, .true.)
    call ft_buf_append_string(b, "split.count", .true.)
    call ft_buf_append_u32(b, 2_int64, .true.)
    call ft_buf_append_u16(b, 2_int32, .true.)
    call ft_buf_append_string(b, "split.tensors.count", .true.)
    call ft_buf_append_u32(b, 5_int64, .true.)
    call ft_buf_append_i32(b, 2_int32, .true.)
    call ft_buf_append_string(b, "dup.w", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 8_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call append_zeros(b, 32_int64)
    call ft_buf_write_file(b, p2, status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) error stop "failed writing dup split shard 2"

    call ft_gguf_inspect_split(p1, sp, status)
    call delete_if_exists(p1)
    call delete_if_exists(p2)
    call ft_gguf_split_free(sp)
    if (status%code /= FT_ERR_FORMAT) then
      error stop "duplicate tensor across split shards must return FT_ERR_FORMAT"
    end if
  end subroutine test_split_duplicate_tensor_rejected

  !> Cut a valid GGUF at every single byte offset through the header, padding,
  !> and final byte, confirming every truncated copy fails cleanly.
  subroutine test_every_byte_truncation()
    character(len=*), parameter :: src = "test_gguf_trunc_src.tmp"
    character(len=*), parameter :: dst = "test_gguf_trunc_dst.tmp"
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: full, info
    integer(int64) :: cut

    call ft_gen_synthetic_gguf_tight(src, .true., status)
    if (.not. ft_is_ok(status)) error stop "failed generating truncation baseline"
    call ft_gguf_inspect(src, full, status)
    if (.not. ft_is_ok(status)) error stop "baseline inspect failed"

    do cut = 0_int64, full%data_offset + 1_int64
      call ft_fixture_truncate_file(src, dst, cut, status)
      if (.not. ft_is_ok(status)) error stop "truncate helper failed"
      call ft_gguf_inspect(dst, info, status)
      if (ft_is_ok(status)) error stop "truncated GGUF unexpectedly succeeded"
      if (status%code /= FT_ERR_TRUNCATED) then
        error stop "truncated GGUF did not return FT_ERR_TRUNCATED"
      end if
      call ft_gguf_free(info)
    end do

    ! Also test cutting 1 byte off the very end of tensor data
    call ft_fixture_truncate_file(src, dst, full%file_size - 1_int64, status)
    if (.not. ft_is_ok(status)) error stop "tail truncate failed"
    call ft_gguf_inspect(dst, info, status)
    if (status%code /= FT_ERR_TRUNCATED) error stop "tail truncation must fail"
    call ft_gguf_free(info)

    call ft_gguf_free(full)
    call delete_if_exists(src)
    call delete_if_exists(dst)
  end subroutine test_every_byte_truncation

  subroutine test_adversarial_mutations()
    character(len=*), parameter :: base = "test_gguf_adv_base.tmp"
    character(len=*), parameter :: mut = "test_gguf_adv_mut.tmp"
    type(ft_status_t) :: status
    type(ft_byte_builder_t) :: b
    integer(int8) :: p4(4), p8(8)

    call ft_gen_synthetic_gguf_tight(base, .true., status)
    if (.not. ft_is_ok(status)) error stop "adv baseline gen failed"

    ! 1. Bad magic -> FT_ERR_FORMAT
    p4 = [88_int8, 71_int8, 85_int8, 70_int8]
    call assert_patched_code(base, mut, 0_int64, p4, FT_ERR_FORMAT, "bad magic")

    ! 2. GGUF v2 (LE and BE) -> FT_ERR_UNSUPPORTED
    p4 = [2_int8, 0_int8, 0_int8, 0_int8]
    call assert_patched_code(base, mut, 4_int64, p4, FT_ERR_UNSUPPORTED, "v2 LE")
    p4 = [0_int8, 0_int8, 0_int8, 2_int8]
    call assert_patched_code(base, mut, 4_int64, p4, FT_ERR_UNSUPPORTED, "v2 BE")

    ! 3. Bogus version -> FT_ERR_FORMAT
    p4 = [1_int8, 2_int8, 3_int8, 4_int8]
    call assert_patched_code(base, mut, 4_int64, p4, FT_ERR_FORMAT, "bogus version")

    ! 4. Absurd tensor_count (2^60) -> FT_ERR_LIMIT
    call ft_encode_i64(ishft(1_int64, 60), p8, 1_int64, .true.)
    call assert_patched_code(base, mut, 8_int64, p8, FT_ERR_LIMIT, "absurd tensor_count")

    ! 5. Absurd kv_count (bit 63 set) -> FT_ERR_LIMIT
    call ft_encode_i64(-1_int64, p8, 1_int64, .true.)
    call assert_patched_code(base, mut, 16_int64, p8, FT_ERR_LIMIT, "bit63 kv_count")

    call delete_if_exists(base)
    call delete_if_exists(mut)

    ! 6. Nested ARRAY (ARRAY of ARRAY) -> FT_ERR_UNSUPPORTED
    call build_single_kv_header(b, "nested", GGUF_TYPE_ARRAY)
    call ft_buf_append_u32(b, int(GGUF_TYPE_ARRAY, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_UNSUPPORTED, "nested array")

    ! 7. Unknown metadata value type 99 -> FT_ERR_UNSUPPORTED
    call build_single_kv_header(b, "badtype", 99_int32)
    call ft_buf_append_byte(b, 0_int8)
    call assert_builder_code(b, mut, FT_ERR_UNSUPPORTED, "unknown kv type")

    ! 8. Invalid bool byte (2) -> FT_ERR_FORMAT
    call build_single_kv_header(b, "badbool", GGUF_TYPE_BOOL)
    call ft_buf_append_byte(b, 2_int8)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "invalid bool byte")

    ! 9. Non-power-of-two general.alignment (24) -> FT_ERR_FORMAT
    call build_single_kv_header(b, "general.alignment", GGUF_TYPE_UINT32)
    call ft_buf_append_u32(b, 24_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "non-pow2 alignment")

    ! 10. Duplicate metadata key -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 0_int64, 2_int64)
    call ft_buf_append_string(b, "dup.key", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_UINT8, int64), .true.)
    call ft_buf_append_byte(b, 1_int8)
    call ft_buf_append_string(b, "dup.key", .true.)
    call ft_buf_append_u32(b, int(GGUF_TYPE_UINT8, int64), .true.)
    call ft_buf_append_byte(b, 2_int8)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "duplicate kv key")

    ! 11. Tensor name > 64 bytes -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, repeat("a", 65), .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 4_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "tensor name > 64 bytes")

    ! 12. n_dims = 5 -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, "t0", .true.)
    call ft_buf_append_u32(b, 5_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "n_dims = 5")

    ! 13. Dimension product overflow ([2^40, 2^40]) -> FT_ERR_LIMIT
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, "ovf", .true.)
    call ft_buf_append_u32(b, 2_int64, .true.)
    call ft_buf_append_i64(b, ishft(1_int64, 40), .true.)
    call ft_buf_append_i64(b, ishft(1_int64, 40), .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_LIMIT, "dim product overflow")

    ! 14. Unknown GGML tensor type 999 -> FT_ERR_UNSUPPORTED
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, "unk", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 32_int64, .true.)
    call ft_buf_append_u32(b, 999_int64, .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_UNSUPPORTED, "unknown tensor type")

    ! 15. Q4_0 with ne[0] = 30 (not divisible by 32) -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, "badblk", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 30_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_Q4_0, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "non-multiple block size")

    ! 16. Unaligned tensor offset (16 when alignment = 32) -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 1_int64, 0_int64)
    call ft_buf_append_string(b, "unaligned", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 8_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 16_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call append_zeros(b, 64_int64)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "unaligned tensor offset")

    ! 17. Overlapping tensor spans (both at offset 0) -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 2_int64, 0_int64)
    call ft_buf_append_string(b, "t_a", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 16_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_append_string(b, "t_b", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 16_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 32_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call append_zeros(b, 128_int64)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "overlapping tensor spans")

    ! 18. Duplicate tensor name -> FT_ERR_FORMAT
    call ft_buf_init(b)
    call append_raw_hdr(b, 2_int64, 0_int64)
    call ft_buf_append_string(b, "same", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 8_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 0_int64, .true.)
    call ft_buf_append_string(b, "same", .true.)
    call ft_buf_append_u32(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 8_int64, .true.)
    call ft_buf_append_u32(b, int(GGML_TYPE_F32, int64), .true.)
    call ft_buf_append_i64(b, 32_int64, .true.)
    call ft_buf_pad_to(b, 32_int64)
    call append_zeros(b, 64_int64)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "duplicate tensor name")

    ! 19. general.alignment as STRING -> FT_ERR_FORMAT
    call build_single_kv_header(b, "general.alignment", 8_int32)
    call ft_buf_append_string(b, "32", .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "string alignment")

    ! 20. general.alignment = 0 -> FT_ERR_FORMAT
    call build_single_kv_header(b, "general.alignment", GGUF_TYPE_UINT32)
    call ft_buf_append_u32(b, 0_int64, .true.)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "zero alignment")

    ! 21. Invalid bool byte inside ARRAY of BOOL -> FT_ERR_FORMAT
    call build_single_kv_header(b, "bad_bool_arr", GGUF_TYPE_ARRAY)
    call ft_buf_append_u32(b, int(GGUF_TYPE_BOOL, int64), .true.)
    call ft_buf_append_i64(b, 2_int64, .true.)
    call ft_buf_append_byte(b, 1_int8)
    call ft_buf_append_byte(b, 9_int8)
    call assert_builder_code(b, mut, FT_ERR_FORMAT, "invalid bool in array")

    ! 22. Truncated string inside ARRAY of STRING -> FT_ERR_TRUNCATED
    call build_single_kv_header(b, "trunc_str_arr", GGUF_TYPE_ARRAY)
    call ft_buf_append_u32(b, 8_int64, .true.)
    call ft_buf_append_i64(b, 1_int64, .true.)
    call ft_buf_append_i64(b, 500_int64, .true.)
    call ft_buf_append_byte(b, 65_int8)
    call assert_builder_code(b, mut, FT_ERR_TRUNCATED, "truncated string in array")
  end subroutine test_adversarial_mutations

  subroutine test_terminal_svg_renderer()
    character(len=*), parameter :: svg_path = "test_terminal_card.tmp"
    character(len=64) :: sample(2)
    type(ft_status_t) :: status
    logical :: ex

    if (ft_xml_escape("a < b & c > ""d""") /= "a &lt; b &amp; c &gt; &quot;d&quot;") then
      error stop "XML escaping failed"
    end if

    sample(1) = "$ fpm test"
    sample(2) = "all checks passed"
    call ft_write_terminal_svg(svg_path, "fortransformer", sample, "footer", status)
    inquire (file=svg_path, exist=ex)
    call delete_if_exists(svg_path)
    if (.not. ft_is_ok(status) .or. .not. ex) then
      error stop "terminal SVG generation failed"
    end if
  end subroutine test_terminal_svg_renderer

  subroutine test_nonexistent_file()
    type(ft_gguf_info_t) :: info
    type(ft_status_t) :: status

    call ft_gguf_inspect("definitely_missing_gguf_file.tmp", info, status)
    if (status%code /= FT_ERR_IO) error stop "missing file must return FT_ERR_IO"
    call ft_gguf_free(info)
  end subroutine test_nonexistent_file

  subroutine append_raw_hdr(b, t_cnt, kv_cnt)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: t_cnt, kv_cnt
    integer(int8), parameter :: magic(4) = [71_int8, 71_int8, 85_int8, 70_int8]

    call ft_buf_append_bytes(b, magic)
    call ft_buf_append_u32(b, 3_int64, .true.)
    call ft_buf_append_i64(b, t_cnt, .true.)
    call ft_buf_append_i64(b, kv_cnt, .true.)
  end subroutine append_raw_hdr

  subroutine build_single_kv_header(b, key, val_type)
    type(ft_byte_builder_t), intent(out) :: b
    character(len=*), intent(in) :: key
    integer(int32), intent(in) :: val_type

    call ft_buf_init(b)
    call append_raw_hdr(b, 0_int64, 1_int64)
    call ft_buf_append_string(b, key, .true.)
    call ft_buf_append_u32(b, int(val_type, int64), .true.)
  end subroutine build_single_kv_header

  subroutine append_zeros(b, n)
    type(ft_byte_builder_t), intent(inout) :: b
    integer(int64), intent(in) :: n
    integer(int64) :: k

    do k = 1_int64, n
      call ft_buf_append_byte(b, 0_int8)
    end do
  end subroutine append_zeros

  subroutine assert_patched_code(base, mut, off0, patch, expected_code, label)
    character(len=*), intent(in) :: base, mut, label
    integer(int64), intent(in) :: off0
    integer(int8), contiguous, intent(in) :: patch(:)
    integer(int32), intent(in) :: expected_code
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info

    call ft_fixture_patch_file(base, mut, off0, patch, status)
    if (.not. ft_is_ok(status)) error stop "patch helper failed: " // label
    call ft_gguf_inspect(mut, info, status)
    call ft_gguf_free(info)
    if (status%code /= expected_code) error stop "unexpected status for: " // label
  end subroutine assert_patched_code

  subroutine assert_builder_code(b, path, expected_code, label)
    type(ft_byte_builder_t), intent(inout) :: b
    character(len=*), intent(in) :: path, label
    integer(int32), intent(in) :: expected_code
    type(ft_status_t) :: status
    type(ft_gguf_info_t) :: info

    call ft_buf_write_file(b, path, status)
    call ft_buf_free(b)
    if (.not. ft_is_ok(status)) error stop "write failed for: " // label
    call ft_gguf_inspect(path, info, status)
    call delete_if_exists(path)
    if (info%kv_count /= 0_int64 .or. allocated(info%kvs)) then
      error stop "failed inspect leaked partial info state for: " // label
    end if
    call ft_gguf_free(info)
    if (status%code /= expected_code) error stop "unexpected status for: " // label
  end subroutine assert_builder_code

end program test_gguf
