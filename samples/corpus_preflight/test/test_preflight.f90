!> Offline strict Fortran 2018 test suite for corpus_preflight (Issue #52).
!> Generates all synthetic documents, manifests, and a tiny F32 GGUF entirely in
!> standard Fortran 2018 with zero downloads and zero committed weights.
program test_preflight
  use fortransformer, only: int8, int64, real64, ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  use corpus_preflight, only: CP_SPLIT_TRAIN, CP_SPLIT_TEST, &
                              CP_REASON_INVALID_UTF8, CP_REASON_DIGEST_COLLISION, &
                              CP_REASON_GROUP_COLLISION, CP_REASON_OVERSIZED, &
                              CP_REASON_MISSING_FILE, CP_REASON_EMPTY_DOC, &
                              cp_config_t, cp_score_policy_t, cp_receipt_t, &
                              cp_doc_score_t, cp_model_metrics_t, &
                              cp_validate_manifest, cp_score_gguf, &
                              cp_aggregate_doc_scores, cp_format_receipt_json, &
                              cp_write_synthetic_fixtures
  implicit none

  call test_valid_and_deterministic_replay()
  call test_changed_input_changes_digest()
  call test_empty_and_unusable_manifest()
  call test_malformed_utf8_rejection()
  call test_cross_split_digest_collision()
  call test_cross_split_group_collision_diff_bytes()
  call test_oversized_and_missing_rejection()
  call test_stub_weighted_vs_unweighted_and_zero_denom()
  call test_synthetic_gguf_independent_doc_scoring()
  print '(a)', "test_preflight: all Issue #52 corpus preflight & receipt checks passed"

contains

  subroutine write_raw(path, bytes)
    character(len=*), intent(in) :: path
    integer(int8), intent(in) :: bytes(:)
    integer :: u, ios
    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) error stop "failed to open temp file for write"
    if (size(bytes) > 0) write (u, iostat=ios) bytes
    close (u)
    if (ios /= 0) error stop "failed to write temp bytes"
  end subroutine write_raw

  subroutine write_str(path, s)
    character(len=*), intent(in) :: path, s
    integer(int8), allocatable :: b(:)
    integer :: i
    allocate (b(len(s)))
    do i = 1, len(s)
      b(i) = int(iachar(s(i:i)), int8)
    end do
    call write_raw(path, b)
    deallocate (b)
  end subroutine write_str

  subroutine del_file(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine del_file

  subroutine test_valid_and_deterministic_replay()
    character(len=:), allocatable :: mpath, j1, j2
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: r1, r2
    type(ft_status_t) :: st

    call cp_write_synthetic_fixtures(".", mpath, st)
    if (.not. ft_is_ok(st)) error stop "fixture generation failed"

    call cp_validate_manifest(mpath, cfg, r1, st)
    if (.not. ft_is_ok(st)) error stop "valid manifest should pass: " // trim(st%message)
    if (r1%n_accepted /= 3 .or. r1%n_rejected /= 0) error stop "wrong valid counts"
    if (r1%splits(CP_SPLIT_TRAIN)%docs_accepted /= 1) error stop "train count mismatch"
    if (r1%splits(CP_SPLIT_TEST)%docs_accepted /= 2) error stop "test count mismatch"
    if (r1%splits(CP_SPLIT_TEST)%unique_groups /= 2) error stop "test unique groups mismatch"

    ! Replay must produce bit-identical JSON receipt with model_metrics=not_run and NO note text
    call cp_validate_manifest(mpath, cfg, r2, st)
    if (.not. ft_is_ok(st)) error stop "replay validation failed"
    j1 = cp_format_receipt_json(r1)
    j2 = cp_format_receipt_json(r2)
    if (j1 /= j2) error stop "deterministic replay receipt mismatch"
    if (index(j1, '"model_metrics":"not_run"') == 0) error stop "missing not_run model_metrics"
    if (index(j1, 'numerical kernel agrees') > 0) error stop "receipt must not leak raw document content"

    call del_file("manifest_valid.tsv")
    call del_file("train_g1_a.txt")
    call del_file("test_short.txt")
    call del_file("test_long.txt")
  end subroutine test_valid_and_deterministic_replay

  subroutine test_changed_input_changes_digest()
    character(len=:), allocatable :: mpath
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: r1, r2
    type(ft_status_t) :: st

    call cp_write_synthetic_fixtures(".", mpath, st)
    if (.not. ft_is_ok(st)) error stop "fixture generation failed"
    call cp_validate_manifest(mpath, cfg, r1, st)
    if (.not. ft_is_ok(st)) error stop "baseline validation failed"

    ! Mutate 1 byte of test_short.txt
    call write_str("test_short.txt", "hello world!" // achar(10))
    call cp_validate_manifest(mpath, cfg, r2, st)
    if (.not. ft_is_ok(st)) error stop "mutated doc validation failed"
    if (r1%corpus_digest_sha256 == r2%corpus_digest_sha256) then
      error stop "1-byte doc change must change corpus_digest_sha256"
    end if

    call del_file("manifest_valid.tsv")
    call del_file("train_g1_a.txt")
    call del_file("test_short.txt")
    call del_file("test_long.txt")
  end subroutine test_changed_input_changes_digest

  subroutine test_empty_and_unusable_manifest()
    character(len=1), parameter :: TAB = achar(9)
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: rec
    type(ft_status_t) :: st

    call write_str("cp_ws_only.txt", "   " // achar(9) // achar(10))
    call write_str("cp_unusable.tsv", &
      "split" // TAB // "group_id" // TAB // "rel_path" // achar(10) // &
      "test" // TAB // "g_empty" // TAB // "cp_ws_only.txt" // achar(10))

    call cp_validate_manifest("cp_unusable.tsv", cfg, rec, st)
    if (ft_is_ok(st)) error stop "unusable-only manifest must be rejected"
    if (trim(rec%error_code) /= "ERR_EMPTY_SPLIT") error stop "expected ERR_EMPTY_SPLIT, got " // trim(rec%error_code)
    if (rec%n_accepted /= 0 .or. rec%reject_by_reason(CP_REASON_EMPTY_DOC) /= 1) then
      error stop "expected 1 empty_doc rejection"
    end if

    call del_file("cp_ws_only.txt")
    call del_file("cp_unusable.tsv")
  end subroutine test_empty_and_unusable_manifest

  subroutine test_malformed_utf8_rejection()
    character(len=1), parameter :: TAB = achar(9)
    integer(int8) :: bad(6)
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: rec
    type(ft_status_t) :: st

    call write_str("cp_ok_train.txt", "clean training text" // achar(10))
    bad = [int(iachar('A'), int8), -1_int8, -2_int8, -127_int8 - 1_int8, int(iachar('Z'), int8), 10_int8]
    call write_raw("cp_bad_utf8.txt", bad)
    call write_str("cp_bad_utf8.tsv", &
      "train" // TAB // "g_tr" // TAB // "cp_ok_train.txt" // achar(10) // &
      "test"  // TAB // "g_te" // TAB // "cp_bad_utf8.txt" // achar(10))

    call cp_validate_manifest("cp_bad_utf8.tsv", cfg, rec, st)
    if (ft_is_ok(st)) error stop "malformed UTF-8 must be rejected"
    if (trim(rec%error_code) /= "ERR_INVALID_UTF8") error stop "expected ERR_INVALID_UTF8"
    if (rec%splits(CP_SPLIT_TEST)%reject_by_reason(CP_REASON_INVALID_UTF8) /= 1) then
      error stop "missing invalid_utf8 split rejection count"
    end if
    if (rec%splits(CP_SPLIT_TEST)%reject_bytes_by_reason(CP_REASON_INVALID_UTF8) /= 6_int64) then
      error stop "invalid_utf8 rejected byte count wrong"
    end if

    call del_file("cp_ok_train.txt")
    call del_file("cp_bad_utf8.txt")
    call del_file("cp_bad_utf8.tsv")
  end subroutine test_malformed_utf8_rejection

  subroutine test_cross_split_digest_collision()
    character(len=1), parameter :: TAB = achar(9)
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: rec
    type(ft_status_t) :: st

    call write_str("cp_dup_a.txt", "identical confidential evaluation sentence." // achar(10))
    call write_str("cp_dup_renamed.txt", "identical confidential evaluation sentence." // achar(10))
    call write_str("cp_dup.tsv", &
      "train" // TAB // "grp_a" // TAB // "cp_dup_a.txt" // achar(10) // &
      "test"  // TAB // "grp_b" // TAB // "cp_dup_renamed.txt" // achar(10))

    call cp_validate_manifest("cp_dup.tsv", cfg, rec, st)
    if (ft_is_ok(st)) error stop "cross-split duplicate digest must fail"
    if (trim(rec%error_code) /= "ERR_DIGEST_COLLISION") then
      error stop "expected ERR_DIGEST_COLLISION, got " // trim(rec%error_code)
    end if
    if (rec%splits(CP_SPLIT_TEST)%reject_by_reason(CP_REASON_DIGEST_COLLISION) /= 1) then
      error stop "missing digest collision count"
    end if

    call del_file("cp_dup_a.txt")
    call del_file("cp_dup_renamed.txt")
    call del_file("cp_dup.tsv")
  end subroutine test_cross_split_digest_collision

  subroutine test_cross_split_group_collision_diff_bytes()
    character(len=1), parameter :: TAB = achar(9)
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: rec
    type(ft_status_t) :: st

    call write_str("cp_grp_tr.txt", "patient or station record version one." // achar(10))
    call write_str("cp_grp_te.txt", "completely different bytes from same source group." // achar(10))
    call write_str("cp_grp.tsv", &
      "train" // TAB // "source_station_42" // TAB // "cp_grp_tr.txt" // achar(10) // &
      "test"  // TAB // "source_station_42" // TAB // "cp_grp_te.txt" // achar(10))

    call cp_validate_manifest("cp_grp.tsv", cfg, rec, st)
    if (ft_is_ok(st)) error stop "cross-split group collision with different bytes must fail"
    if (trim(rec%error_code) /= "ERR_GROUP_COLLISION") then
      error stop "expected ERR_GROUP_COLLISION, got " // trim(rec%error_code)
    end if
    if (rec%splits(CP_SPLIT_TEST)%reject_by_reason(CP_REASON_GROUP_COLLISION) /= 1) then
      error stop "missing group collision count"
    end if

    call del_file("cp_grp_tr.txt")
    call del_file("cp_grp_te.txt")
    call del_file("cp_grp.tsv")
  end subroutine test_cross_split_group_collision_diff_bytes

  subroutine test_oversized_and_missing_rejection()
    character(len=1), parameter :: TAB = achar(9)
    type(cp_config_t) :: cfg
    type(cp_receipt_t) :: rec
    type(ft_status_t) :: st

    cfg%max_doc_bytes = 20_int64
    call write_str("cp_big.txt", "this document is definitely longer than twenty bytes." // achar(10))
    call write_str("cp_big.tsv", &
      "train" // TAB // "g1" // TAB // "cp_big.txt" // achar(10) // &
      "test"  // TAB // "g2" // TAB // "does_not_exist.txt" // achar(10))

    call cp_validate_manifest("cp_big.tsv", cfg, rec, st)
    if (ft_is_ok(st)) error stop "oversized and missing files must be rejected"
    if (rec%reject_by_reason(CP_REASON_OVERSIZED) /= 1) error stop "expected 1 oversized rejection"
    if (rec%reject_by_reason(CP_REASON_MISSING_FILE) /= 1) error stop "expected 1 missing_file rejection"

    call del_file("cp_big.txt")
    call del_file("cp_big.tsv")
  end subroutine test_oversized_and_missing_rejection

  subroutine test_stub_weighted_vs_unweighted_and_zero_denom()
    type(cp_doc_score_t) :: ds(2), dz(1)
    type(cp_model_metrics_t) :: m
    type(ft_status_t) :: st
    real(real64) :: expected_weighted, expected_unweighted

    ! Pure-Fortran stub with known unequal-length totals:
    ! Doc 1: 2 scored tokens, total_nll = 4.0 -> doc_ppl = exp(2.0) = 7.389056
    ! Doc 2: 8 scored tokens, total_nll = 8.0 -> doc_ppl = exp(1.0) = 2.718282
    ! True weighted aggregate: exp((4.0 + 8.0) / (2 + 8)) = exp(1.2) = 3.320117
    ! Wrong unweighted doc mean: (exp(2.0) + exp(1.0)) / 2 = 5.053669
    ds(1) = cp_doc_score_t(doc_index=1, rel_path="short.txt", tokens_total=3, &
                           tokens_scored=2, tokens_skipped=1, tokens_excluded=0, &
                           total_nll=4.0_real64, doc_ppl=exp(2.0_real64), scored=.true.)
    ds(2) = cp_doc_score_t(doc_index=2, rel_path="long.txt", tokens_total=9, &
                           tokens_scored=8, tokens_skipped=1, tokens_excluded=0, &
                           total_nll=8.0_real64, doc_ppl=exp(1.0_real64), scored=.true.)
    m = cp_model_metrics_t()
    m%is_stub = .true.
    call cp_aggregate_doc_scores(ds, m, st)
    if (.not. ft_is_ok(st)) error stop "stub aggregation failed"
    if (trim(m%scoring_status) /= "stub_unverified") error stop "stub must be labeled stub_unverified"

    expected_weighted = exp(12.0_real64 / 10.0_real64)
    expected_unweighted = 0.5_real64 * (exp(2.0_real64) + exp(1.0_real64))
    if (abs(m%weighted_ppl - expected_weighted) > 1.0e-12_real64) error stop "weighted ppl mismatch"
    if (abs(m%unweighted_mean_doc_ppl - expected_unweighted) > 1.0e-12_real64) error stop "unweighted ref mismatch"
    if (abs(m%weighted_ppl - m%unweighted_mean_doc_ppl) < 1.0_real64) then
      error stop "unequal-length stub must separate weighted from unweighted mean"
    end if

    ! Zero denominator guard: never report perplexity when scored tokens == 0
    dz(1) = cp_doc_score_t(doc_index=1, rel_path="tiny.txt", tokens_total=1, &
                           tokens_scored=0, tokens_skipped=0, tokens_excluded=1, &
                           total_nll=0.0_real64, doc_ppl=0.0_real64, scored=.false.)
    m = cp_model_metrics_t()
    call cp_aggregate_doc_scores(dz, m, st)
    if (ft_is_ok(st)) error stop "zero denominator must fail with ERR_ZERO_DENOMINATOR"
    if (m%ppl_valid) error stop "ppl_valid must be false on zero denominator"
    if (m%tokens_excluded /= 1_int64) error stop "excluded token count wrong"
  end subroutine test_stub_weighted_vs_unweighted_and_zero_denom

  subroutine test_synthetic_gguf_independent_doc_scoring()
    character(len=:), allocatable :: mpath, json1, json2
    type(cp_config_t) :: cfg
    type(cp_score_policy_t) :: pol
    type(cp_receipt_t) :: r1, r2
    type(ft_status_t) :: st

    call ft_gen_synthetic_llama_f32_gguf("cp_tiny_llama.gguf", 2, 16, 4, 2, 32, 64, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "synthetic tiny GGUF generation failed"

    call cp_write_synthetic_fixtures(".", mpath, st)
    if (.not. ft_is_ok(st)) error stop "fixture generation failed"

    call cp_validate_manifest(mpath, cfg, r1, st)
    if (.not. ft_is_ok(st)) error stop "manifest validation failed"

    pol%target_split = "test"
    pol%add_bos = .true.
    pol%ctx_len = 64
    pol%stride = 32
    pol%deterministic = .true.

    call cp_score_gguf(mpath, "cp_tiny_llama.gguf", pol, r1, st)
    if (.not. ft_is_ok(st)) error stop "synthetic GGUF scoring failed: " // trim(st%message)
    if (trim(r1%metrics%scoring_status) /= "scored") error stop "expected scored status"
    if (r1%metrics%docs_scored /= 2) error stop "expected 2 independently scored test docs"
    if (r1%metrics%tokens_scored <= 0_int64 .or. .not. r1%metrics%ppl_valid) error stop "invalid ppl result"
    if (abs(r1%metrics%weighted_ppl - r1%metrics%unweighted_mean_doc_ppl) < 1.0e-5_real64) then
      error stop "unequal-length GGUF pair must distinguish weighted ppl from doc-mean ppl"
    end if

    ! Replay scoring must produce bit-identical JSON receipt including model/tokenizer digests
    call cp_validate_manifest(mpath, cfg, r2, st)
    call cp_score_gguf(mpath, "cp_tiny_llama.gguf", pol, r2, st)
    json1 = cp_format_receipt_json(r1)
    json2 = cp_format_receipt_json(r2)
    if (json1 /= json2) error stop "scored GGUF receipt replay was not deterministic"
    if (index(json1, r1%metrics%model_sha256) == 0) error stop "model_sha256 missing from receipt"

    call del_file("cp_tiny_llama.gguf")
    call del_file("manifest_valid.tsv")
    call del_file("train_g1_a.txt")
    call del_file("test_short.txt")
    call del_file("test_long.txt")
  end subroutine test_synthetic_gguf_independent_doc_scoring

end program test_preflight
