!> Offline Fortran 2018 corpus manifest validator and reproducible evaluation
!> receipt builder over the public fortransformer library API (Issue #52).
!>
!> Manifest format (strict TSV, UTF-8, no format guessing):
!>   Optional header line: split<TAB>group_id<TAB>rel_path
!>   Blank lines and '#' comment lines are ignored.
!>   Each record MUST have exactly 3 tab-separated non-empty fields:
!>     split    : one of "train", "val", "test"
!>     group_id : source-group identifier (alphanumeric, '_', '-', '.', ':')
!>     rel_path : strictly relative path inside manifest base dir (no '..')
module corpus_preflight
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int8, int32, int64, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                            FT_ERR_IO, FT_ERR_FORMAT, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, &
                            ft_sha256_bytes, ft_sha256_string, ft_sha256_file, &
                            ft_utf8_decode_strict, ft_json_escape, ft_json_real64, &
                            ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, &
                            ft_tokenizer_t, ft_tokenizer_load_gguf, ft_tokenizer_free, &
                            ft_tokenizer_encode, ft_tokenizer_token_text, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_ppl_result_t, ft_eval_perplexity, FT_KV_F32
  implicit none
  private

  integer, parameter, public :: CP_SPLIT_NONE  = 0
  integer, parameter, public :: CP_SPLIT_TRAIN = 1
  integer, parameter, public :: CP_SPLIT_VAL   = 2
  integer, parameter, public :: CP_SPLIT_TEST  = 3

  integer, parameter, public :: CP_REASON_OK                   = 0
  integer, parameter, public :: CP_REASON_MALFORMED_ENTRY      = 1
  integer, parameter, public :: CP_REASON_MISSING_FILE         = 2
  integer, parameter, public :: CP_REASON_EMPTY_DOC            = 3
  integer, parameter, public :: CP_REASON_INVALID_UTF8         = 4
  integer, parameter, public :: CP_REASON_OVERSIZED            = 5
  integer, parameter, public :: CP_REASON_DIGEST_COLLISION     = 6
  integer, parameter, public :: CP_REASON_GROUP_COLLISION      = 7
  integer, parameter, public :: CP_N_REASONS                   = 7

  integer, parameter, public :: CP_MAX_DOCS_DEFAULT            = 4096
  integer(int64), parameter, public :: CP_MAX_DOC_BYTES_DEFAULT = 1048576_int64

  type, public :: cp_config_t
    integer :: max_docs = CP_MAX_DOCS_DEFAULT
    integer(int64) :: max_doc_bytes = CP_MAX_DOC_BYTES_DEFAULT
    logical :: require_nonempty_present_splits = .true.
  end type cp_config_t

  type, public :: cp_doc_record_t
    integer :: line_no = 0
    integer :: split_id = CP_SPLIT_NONE
    character(len=16) :: split_name = ""
    character(len=128) :: group_id = ""
    character(len=256) :: rel_path = ""
    integer(int64) :: n_bytes = 0_int64
    character(len=64) :: sha256 = ""
    logical :: accepted = .false.
    integer :: reason_code = CP_REASON_OK
    character(len=32) :: reason_name = "accepted"
  end type cp_doc_record_t

  type, public :: cp_split_stats_t
    logical :: present_in_manifest = .false.
    integer :: docs_accepted = 0
    integer :: docs_rejected = 0
    integer(int64) :: bytes_accepted = 0_int64
    integer(int64) :: bytes_rejected = 0_int64
    integer :: unique_groups = 0
    integer :: reject_by_reason(CP_N_REASONS) = 0
    integer(int64) :: reject_bytes_by_reason(CP_N_REASONS) = 0_int64
  end type cp_split_stats_t

  type, public :: cp_score_policy_t
    character(len=16) :: target_split = "test"
    logical :: add_bos = .true.
    integer :: ctx_len = 256
    integer :: stride = 128
    logical :: use_opt = .false.
    logical :: use_par = .false.
    logical :: deterministic = .false.
  end type cp_score_policy_t

  type, public :: cp_doc_score_t
    integer :: doc_index = 0
    character(len=256) :: rel_path = ""
    integer :: tokens_total = 0
    integer :: tokens_scored = 0
    integer :: tokens_skipped = 0
    integer :: tokens_excluded = 0
    real(real64) :: total_nll = 0.0_real64
    real(real64) :: doc_ppl = 0.0_real64
    logical :: scored = .false.
  end type cp_doc_score_t

  type, public :: cp_model_metrics_t
    logical :: ran = .false.
    logical :: is_stub = .false.
    character(len=32) :: scoring_status = "not_run"
    character(len=64) :: model_sha256 = ""
    character(len=64) :: model_arch = ""
    character(len=64) :: tokenizer_model = ""
    integer :: tokenizer_vocab_size = 0
    character(len=64) :: tokenizer_sha256 = ""
    character(len=16) :: scoring_split = ""
    logical :: add_bos = .true.
    integer :: ctx_len = 0
    integer :: stride = 0
    integer :: docs_scored = 0
    integer :: docs_skipped = 0
    integer(int64) :: tokens_total = 0_int64
    integer(int64) :: tokens_scored = 0_int64
    integer(int64) :: tokens_skipped = 0_int64
    integer(int64) :: tokens_excluded = 0_int64
    integer(int64) :: utf8_bytes_scored = 0_int64
    real(real64) :: sum_nll = 0.0_real64
    real(real64) :: mean_nll = 0.0_real64
    real(real64) :: weighted_ppl = 0.0_real64
    real(real64) :: unweighted_mean_doc_ppl = 0.0_real64
    logical :: ppl_valid = .false.
    type(cp_doc_score_t), allocatable :: doc_scores(:)
  end type cp_model_metrics_t

  type, public :: cp_receipt_t
    character(len=32) :: schema = "ft_corpus_receipt_v1"
    character(len=64) :: manifest_sha256 = ""
    character(len=64) :: corpus_digest_sha256 = ""
    character(len=32) :: validation_status = "not_checked"
    character(len=64) :: error_code = "NONE"
    character(len=256) :: error_detail = ""
    integer :: n_records = 0
    integer :: n_accepted = 0
    integer :: n_rejected = 0
    integer(int64) :: bytes_accepted = 0_int64
    integer(int64) :: bytes_rejected = 0_int64
    integer :: reject_by_reason(CP_N_REASONS) = 0
    integer(int64) :: reject_bytes_by_reason(CP_N_REASONS) = 0_int64
    type(cp_split_stats_t) :: splits(3) = cp_split_stats_t()
    type(cp_doc_record_t), allocatable :: docs(:)
    type(cp_model_metrics_t) :: metrics = cp_model_metrics_t()
  end type cp_receipt_t

  public :: cp_reason_name, cp_split_name, cp_parse_split
  public :: cp_validate_manifest, cp_score_gguf, cp_aggregate_doc_scores
  public :: cp_format_receipt_json, cp_print_receipt_summary
  public :: cp_write_synthetic_fixtures

contains

  pure function cp_reason_name(code) result(name)
    integer, intent(in) :: code
    character(len=32) :: name
    select case (code)
    case (CP_REASON_OK)
      name = "accepted"
    case (CP_REASON_MALFORMED_ENTRY)
      name = "malformed_entry"
    case (CP_REASON_MISSING_FILE)
      name = "missing_file"
    case (CP_REASON_EMPTY_DOC)
      name = "empty_doc"
    case (CP_REASON_INVALID_UTF8)
      name = "invalid_utf8"
    case (CP_REASON_OVERSIZED)
      name = "oversized"
    case (CP_REASON_DIGEST_COLLISION)
      name = "duplicate_digest_cross_split"
    case (CP_REASON_GROUP_COLLISION)
      name = "group_leak_cross_split"
    case default
      name = "unknown_error"
    end select
  end function cp_reason_name

  pure function cp_split_name(sid) result(name)
    integer, intent(in) :: sid
    character(len=16) :: name
    select case (sid)
    case (CP_SPLIT_TRAIN)
      name = "train"
    case (CP_SPLIT_VAL)
      name = "val"
    case (CP_SPLIT_TEST)
      name = "test"
    case default
      name = "unknown"
    end select
  end function cp_split_name

  pure integer function cp_parse_split(s) result(sid)
    character(len=*), intent(in) :: s
    select case (trim(s))
    case ("train")
      sid = CP_SPLIT_TRAIN
    case ("val")
      sid = CP_SPLIT_VAL
    case ("test")
      sid = CP_SPLIT_TEST
    case default
      sid = CP_SPLIT_NONE
    end select
  end function cp_parse_split

  pure logical function is_safe_group_id(gid) result(ok)
    character(len=*), intent(in) :: gid
    integer :: i, ic, n
    n = len_trim(gid)
    ok = (n > 0 .and. n <= 128)
    if (.not. ok) return
    do i = 1, n
      ic = iachar(gid(i:i))
      if (.not. ((ic >= iachar('a') .and. ic <= iachar('z')) .or. &
                 (ic >= iachar('A') .and. ic <= iachar('Z')) .or. &
                 (ic >= iachar('0') .and. ic <= iachar('9')) .or. &
                 gid(i:i) == '_' .or. gid(i:i) == '-' .or. &
                 gid(i:i) == '.' .or. gid(i:i) == ':')) then
        ok = .false.
        return
      end if
    end do
  end function is_safe_group_id

  pure logical function is_win_reserved_name(seg) result(bad)
    character(len=*), intent(in) :: seg
    character(len=32) :: up
    integer :: i, ic, n, dot_pos
    bad = .false.
    n = len_trim(seg)
    if (n <= 0) return
    if (seg(n:n) == '.' .or. seg(n:n) == ' ') then
      bad = .true.; return
    end if
    dot_pos = index(seg(1:n), '.')
    if (dot_pos > 1) then
      n = dot_pos - 1
    else if (dot_pos == 1) then
      bad = .true.; return
    end if
    if (n > 8) return
    up = ""
    do i = 1, n
      ic = iachar(seg(i:i))
      if (ic >= iachar('a') .and. ic <= iachar('z')) then
        up(i:i) = achar(ic - 32)
      else
        up(i:i) = seg(i:i)
      end if
    end do
    select case (trim(up))
    case ("CON", "PRN", "AUX", "NUL", &
          "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", &
          "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9")
      bad = .true.
    end select
  end function is_win_reserved_name

  pure logical function is_safe_rel_path(rp) result(ok)
    character(len=*), intent(in) :: rp
    integer :: i, n, ic, seg_start
    character(len=256) :: seg
    logical :: is_sep
    n = len_trim(rp)
    ok = (n > 0 .and. n <= 256)
    if (.not. ok) return
    if (rp(1:1) == '/' .or. rp(1:1) == '\') then
      ok = .false.; return
    end if
    do i = 1, n
      ic = iachar(rp(i:i))
      if (ic < 32 .or. ic == 127 .or. rp(i:i) == '\' .or. rp(i:i) == ':') then
        ok = .false.; return
      end if
      if (i < n) then
        if (rp(i:i+1) == '//') then
          ok = .false.; return
        end if
      end if
    end do
    seg_start = 1
    do i = 1, n + 1
      is_sep = (i > n)
      if (.not. is_sep) is_sep = (rp(i:i) == '/')
      if (is_sep) then
        if (i == seg_start) then
          ok = .false.; return
        end if
        seg = rp(seg_start:i-1)
        if (trim(seg) == ".." .or. trim(seg) == "." .or. is_win_reserved_name(seg)) then
          ok = .false.; return
        end if
        seg_start = i + 1
      end if
    end do
  end function is_safe_rel_path

  pure function dirname_of(path) result(dir)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: dir
    integer :: i, n, slash_pos
    n = len_trim(path)
    slash_pos = 0
    do i = n, 1, -1
      if (path(i:i) == '/' .or. path(i:i) == '\') then
        slash_pos = i
        exit
      end if
    end do
    if (slash_pos <= 0) then
      dir = "."
    else if (slash_pos == 1) then
      dir = path(1:1)
    else
      dir = path(1:slash_pos-1)
    end if
  end function dirname_of

  pure function join_path(base_dir, rel_path) result(full_path)
    character(len=*), intent(in) :: base_dir, rel_path
    character(len=:), allocatable :: full_path
    integer :: n
    n = len_trim(base_dir)
    if (n == 0 .or. trim(base_dir) == ".") then
      full_path = trim(rel_path)
    else if (base_dir(n:n) == '/' .or. base_dir(n:n) == '\') then
      full_path = base_dir(1:n) // trim(rel_path)
    else
      full_path = base_dir(1:n) // "/" // trim(rel_path)
    end if
  end function join_path

  pure logical function is_valid_utf8_bytes(raw) result(ok)
    integer(int8), intent(in) :: raw(:)
    character(len=:), allocatable :: txt
    integer :: n, i, p
    integer(int32) :: cp, n_read
    logical :: step_ok
    n = size(raw)
    allocate (character(len=n) :: txt)
    do i = 1, n
      txt(i:i) = char(iand(int(raw(i)), 255))
    end do
    p = 1
    ok = .true.
    do while (p <= n)
      call ft_utf8_decode_strict(txt, p, cp, n_read, step_ok)
      if (.not. step_ok .or. n_read <= 0_int32) then
        ok = .false.
        return
      end if
      p = p + int(n_read)
    end do
  end function is_valid_utf8_bytes

  pure logical function is_all_whitespace_bytes(raw) result(all_ws)
    integer(int8), intent(in) :: raw(:)
    integer :: i, b
    all_ws = .true.
    do i = 1, size(raw)
      b = iand(int(raw(i)), 255)
      if (b /= 32 .and. b /= 9 .and. b /= 10 .and. b /= 13) then
        all_ws = .false.
        return
      end if
    end do
  end function is_all_whitespace_bytes

  subroutine read_bounded_file(path, max_bytes, raw, file_sz, exists_ok, oversized, status)
    character(len=*), intent(in) :: path
    integer(int64), intent(in) :: max_bytes
    integer(int8), allocatable, intent(out) :: raw(:)
    integer(int64), intent(out) :: file_sz
    logical, intent(out) :: exists_ok, oversized
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, astat

    exists_ok = .false.
    oversized = .false.
    file_sz = 0_int64
    status = ft_status_ok()

    open (newunit=u, file=trim(path), access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      exists_ok = .false.
      return
    end if
    exists_ok = .true.
    inquire (unit=u, size=file_sz, iostat=ios)
    if (ios /= 0 .or. file_sz < 0_int64) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot inquire file size")
      return
    end if
    if (file_sz > max_bytes) then
      close (u)
      oversized = .true.
      return
    end if
    allocate (raw(file_sz), stat=astat)
    if (astat /= 0) then
      close (u)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory reading document")
      return
    end if
    if (file_sz > 0_int64) then
      read (u, iostat=ios) raw
      if (ios /= 0) then
        close (u)
        deallocate (raw)
        status = ft_status_err(FT_ERR_IO, "failed reading document bytes")
        return
      end if
    end if
    close (u)
  end subroutine read_bounded_file

  subroutine parse_tsv_three(line, f1, f2, f3, ok)
    character(len=*), intent(in) :: line
    character(len=*), intent(out) :: f1, f2, f3
    logical, intent(out) :: ok
    integer :: n, t1, t2, t3
    character(len=1), parameter :: TAB = achar(9)

    f1 = ""; f2 = ""; f3 = ""; ok = .false.
    n = len_trim(line)
    if (n == 0) return
    t1 = index(line(1:n), TAB)
    if (t1 <= 1 .or. t1 >= n) return
    t2 = index(line(t1+1:n), TAB)
    if (t2 <= 1) return
    t2 = t1 + t2
    if (t2 >= n) return
    t3 = index(line(t2+1:n), TAB)
    if (t3 > 0) return

    if (t1 - 1 > len(f1) .or. (t2 - t1 - 1) > len(f2) .or. (n - t2) > len(f3)) return
    f1 = line(1:t1-1)
    f2 = line(t1+1:t2-1)
    f3 = line(t2+1:n)
    if (len_trim(f1) == 0 .or. len_trim(f2) == 0 .or. len_trim(f3) == 0) return
    ok = .true.
  end subroutine parse_tsv_three

  pure function strip_cr(s) result(out)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: out
    integer :: n
    n = len_trim(s)
    if (n > 0) then
      if (iachar(s(n:n)) == 13) n = n - 1
    end if
    if (n <= 0) then
      out = ""
    else
      out = s(1:n)
    end if
  end function strip_cr

  subroutine record_rejection_buf(rec, receipt)
    type(cp_doc_record_t), intent(inout) :: rec
    type(cp_receipt_t), intent(inout) :: receipt
    integer :: r, s
    rec%accepted = .false.
    rec%reason_name = cp_reason_name(rec%reason_code)
    receipt%n_rejected = receipt%n_rejected + 1
    receipt%bytes_rejected = receipt%bytes_rejected + rec%n_bytes
    r = rec%reason_code
    if (r >= 1 .and. r <= CP_N_REASONS) then
      receipt%reject_by_reason(r) = receipt%reject_by_reason(r) + 1
      receipt%reject_bytes_by_reason(r) = receipt%reject_bytes_by_reason(r) + rec%n_bytes
    end if
    s = rec%split_id
    if (s >= 1 .and. s <= 3) then
      receipt%splits(s)%present_in_manifest = .true.
      receipt%splits(s)%docs_rejected = receipt%splits(s)%docs_rejected + 1
      receipt%splits(s)%bytes_rejected = receipt%splits(s)%bytes_rejected + rec%n_bytes
      if (r >= 1 .and. r <= CP_N_REASONS) then
        receipt%splits(s)%reject_by_reason(r) = receipt%splits(s)%reject_by_reason(r) + 1
        receipt%splits(s)%reject_bytes_by_reason(r) = &
          receipt%splits(s)%reject_bytes_by_reason(r) + rec%n_bytes
      end if
    end if
  end subroutine record_rejection_buf

  subroutine record_rejection_idx(receipt, idx)
    type(cp_receipt_t), intent(inout) :: receipt
    integer, intent(in) :: idx
    integer :: r, s
    receipt%docs(idx)%accepted = .false.
    receipt%docs(idx)%reason_name = cp_reason_name(receipt%docs(idx)%reason_code)
    receipt%n_rejected = receipt%n_rejected + 1
    receipt%bytes_rejected = receipt%bytes_rejected + receipt%docs(idx)%n_bytes
    r = receipt%docs(idx)%reason_code
    if (r >= 1 .and. r <= CP_N_REASONS) then
      receipt%reject_by_reason(r) = receipt%reject_by_reason(r) + 1
      receipt%reject_bytes_by_reason(r) = receipt%reject_bytes_by_reason(r) + receipt%docs(idx)%n_bytes
    end if
    s = receipt%docs(idx)%split_id
    if (s >= 1 .and. s <= 3) then
      receipt%splits(s)%present_in_manifest = .true.
      receipt%splits(s)%docs_rejected = receipt%splits(s)%docs_rejected + 1
      receipt%splits(s)%bytes_rejected = receipt%splits(s)%bytes_rejected + receipt%docs(idx)%n_bytes
      if (r >= 1 .and. r <= CP_N_REASONS) then
        receipt%splits(s)%reject_by_reason(r) = receipt%splits(s)%reject_by_reason(r) + 1
        receipt%splits(s)%reject_bytes_by_reason(r) = &
          receipt%splits(s)%reject_bytes_by_reason(r) + receipt%docs(idx)%n_bytes
      end if
    end if
  end subroutine record_rejection_idx

  pure integer(int8) function u8_to_i8(u) result(b)
    integer, intent(in) :: u
    if (u > 127) then
      b = int(u - 256, int8)
    else
      b = int(u, int8)
    end if
  end function u8_to_i8

  !> Validate a corpus manifest BEFORE loading any model.
  !> Fails with a named error_code on malformed entries, missing/unusable/non-UTF-8/
  !> oversized docs, empty present splits, cross-split exact digest collisions, or
  !> cross-split source-group collisions.
  subroutine cp_validate_manifest(manifest_path, cfg, receipt, status)
    character(len=*), intent(in) :: manifest_path
    type(cp_config_t), intent(in) :: cfg
    type(cp_receipt_t), intent(out) :: receipt
    type(ft_status_t), intent(out) :: status

    character(len=:), allocatable :: base_dir, full_path, clean_line, digest_buf, mstr
    type(cp_doc_record_t), allocatable :: buf(:), tmp(:)
    integer(int8), allocatable :: mraw(:), draw(:)
    integer :: line_no, cap, n_rec, i, j, s, astat, idx_i, idx_j, mp, ml_end, mlen, bi
    integer(int64) :: msz, dsz
    logical :: m_exists, m_over, d_exists, d_over, saw_data, ok3, is_dup
    logical :: has_malformed, has_utf8_err, has_oversized, has_missing, has_empty_doc
    logical :: has_digest_col, has_group_col
    character(len=32) :: f1
    character(len=128) :: f2
    character(len=256) :: f3
    character(len=32) :: num_buf
    integer, allocatable :: order(:)
    character(len=512) :: key_i, key_j
    type(ft_status_t) :: io_st

    receipt = cp_receipt_t()
    status = ft_status_ok()

    if (cfg%max_docs <= 0 .or. cfg%max_docs > 1000000 .or. &
        cfg%max_doc_bytes <= 0_int64 .or. cfg%max_doc_bytes > int(huge(0_int32), int64)) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_INVALID_CONFIG"
      receipt%error_detail = "max_docs or max_doc_bytes out of safe bounds"
      status = ft_status_err(FT_ERR_INVALID_ARG, trim(receipt%error_detail))
      return
    end if

    call read_bounded_file(manifest_path, 4194304_int64, mraw, msz, m_exists, m_over, io_st)
    if (.not. m_exists) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_MANIFEST_MISSING"
      receipt%error_detail = "manifest file does not exist or cannot be opened"
      status = ft_status_err(FT_ERR_IO, trim(receipt%error_detail))
      return
    end if
    if (m_over .or. .not. ft_is_ok(io_st)) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_MANIFEST_IO"
      receipt%error_detail = "manifest exceeds 4 MiB cap or failed read"
      status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
      return
    end if
    if (.not. is_valid_utf8_bytes(mraw)) then
      deallocate (mraw)
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_MANIFEST_UTF8"
      receipt%error_detail = "manifest file contains invalid UTF-8 bytes"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_detail))
      return
    end if
    call ft_sha256_bytes(mraw, receipt%manifest_sha256)

    ! Parse lines directly from already-validated mraw buffer (eliminates TOCTOU and silent truncation)
    mlen = int(msz)
    allocate (character(len=mlen) :: mstr, stat=astat)
    if (astat /= 0) then
      deallocate (mraw)
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_OOM"
      receipt%error_detail = "out of memory decoding manifest buffer"
      status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
      return
    end if
    do bi = 1, mlen
      mstr(bi:bi) = char(iand(int(mraw(bi)), 255))
    end do
    deallocate (mraw)

    base_dir = dirname_of(manifest_path)
    cap = 64
    allocate (buf(cap), stat=astat)
    if (astat /= 0) then
      deallocate (mstr)
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_OOM"
      receipt%error_detail = "out of memory allocating manifest buffer"
      status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
      return
    end if
    n_rec = 0
    line_no = 0
    saw_data = .false.
    has_malformed = .false.; has_utf8_err = .false.; has_oversized = .false.
    has_missing = .false.; has_empty_doc = .false.
    has_digest_col = .false.; has_group_col = .false.

    mp = 1
    do while (mp <= mlen)
      ml_end = index(mstr(mp:mlen), achar(10))
      line_no = line_no + 1
      if (ml_end == 0) then
        clean_line = strip_cr(mstr(mp:mlen))
        mp = mlen + 1
      else
        if (ml_end > 1) then
          clean_line = strip_cr(mstr(mp:mp + ml_end - 2))
        else
          clean_line = ""
        end if
        mp = mp + ml_end
      end if
      if (len_trim(clean_line) == 0) cycle
      if (clean_line(1:1) == '#') cycle

      if (.not. saw_data) then
        call parse_tsv_three(clean_line, f1, f2, f3, ok3)
        if (ok3 .and. trim(f1) == "split" .and. trim(f2) == "group_id" .and. trim(f3) == "rel_path") then
          saw_data = .true.
          cycle
        end if
      end if
      saw_data = .true.

      if (n_rec >= cfg%max_docs) then
        deallocate (buf, mstr)
        receipt%validation_status = "failed"
        receipt%error_code = "ERR_MAX_DOCS"
        receipt%error_detail = "manifest exceeds configured max_docs cap"
        status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
        return
      end if
      if (n_rec >= cap) then
        cap = min(cfg%max_docs, cap * 2)
        allocate (tmp(cap), stat=astat)
        if (astat /= 0) then
          deallocate (buf, mstr)
          receipt%validation_status = "failed"
          receipt%error_code = "ERR_OOM"
          receipt%error_detail = "out of memory growing manifest buffer"
          status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
          return
        end if
        tmp(1:n_rec) = buf(1:n_rec)
        call move_alloc(tmp, buf)
      end if

      n_rec = n_rec + 1
      buf(n_rec) = cp_doc_record_t()
      buf(n_rec)%line_no = line_no

      if (len(clean_line) > 1024) then
        buf(n_rec)%reason_code = CP_REASON_MALFORMED_ENTRY
        call record_rejection_buf(buf(n_rec), receipt)
        has_malformed = .true.
        cycle
      end if

      call parse_tsv_three(clean_line, f1, f2, f3, ok3)
      if (.not. ok3) then
        buf(n_rec)%reason_code = CP_REASON_MALFORMED_ENTRY
        call record_rejection_buf(buf(n_rec), receipt)
        has_malformed = .true.
        cycle
      end if

      buf(n_rec)%split_name = trim(f1)
      buf(n_rec)%split_id = cp_parse_split(f1)
      buf(n_rec)%group_id = trim(f2)
      buf(n_rec)%rel_path = trim(f3)

      if (buf(n_rec)%split_id == CP_SPLIT_NONE .or. &
          .not. is_safe_group_id(f2) .or. .not. is_safe_rel_path(f3)) then
        buf(n_rec)%reason_code = CP_REASON_MALFORMED_ENTRY
        call record_rejection_buf(buf(n_rec), receipt)
        has_malformed = .true.
        cycle
      end if

      receipt%splits(buf(n_rec)%split_id)%present_in_manifest = .true.
      full_path = join_path(base_dir, buf(n_rec)%rel_path)
      call read_bounded_file(full_path, cfg%max_doc_bytes, draw, dsz, d_exists, d_over, io_st)
      buf(n_rec)%n_bytes = max(dsz, 0_int64)

      if (.not. d_exists .or. .not. ft_is_ok(io_st)) then
        buf(n_rec)%reason_code = CP_REASON_MISSING_FILE
        call record_rejection_buf(buf(n_rec), receipt)
        has_missing = .true.
        cycle
      end if
      if (d_over) then
        buf(n_rec)%reason_code = CP_REASON_OVERSIZED
        call record_rejection_buf(buf(n_rec), receipt)
        has_oversized = .true.
        cycle
      end if
      if (dsz == 0_int64) then
        if (allocated(draw)) deallocate (draw)
        buf(n_rec)%reason_code = CP_REASON_EMPTY_DOC
        call record_rejection_buf(buf(n_rec), receipt)
        has_empty_doc = .true.
        cycle
      end if
      if (.not. is_valid_utf8_bytes(draw)) then
        call ft_sha256_bytes(draw, buf(n_rec)%sha256)
        deallocate (draw)
        buf(n_rec)%reason_code = CP_REASON_INVALID_UTF8
        call record_rejection_buf(buf(n_rec), receipt)
        has_utf8_err = .true.
        cycle
      end if
      if (is_all_whitespace_bytes(draw)) then
        call ft_sha256_bytes(draw, buf(n_rec)%sha256)
        deallocate (draw)
        buf(n_rec)%reason_code = CP_REASON_EMPTY_DOC
        call record_rejection_buf(buf(n_rec), receipt)
        has_empty_doc = .true.
        cycle
      end if

      call ft_sha256_bytes(draw, buf(n_rec)%sha256)
      deallocate (draw)
      buf(n_rec)%accepted = .true.
      buf(n_rec)%reason_code = CP_REASON_OK
      buf(n_rec)%reason_name = "accepted"
      receipt%n_accepted = receipt%n_accepted + 1
      receipt%bytes_accepted = receipt%bytes_accepted + buf(n_rec)%n_bytes
      s = buf(n_rec)%split_id
      receipt%splits(s)%docs_accepted = receipt%splits(s)%docs_accepted + 1
      receipt%splits(s)%bytes_accepted = receipt%splits(s)%bytes_accepted + buf(n_rec)%n_bytes
    end do
    deallocate (mstr)

    allocate (receipt%docs(n_rec), stat=astat)
    if (astat /= 0) then
      deallocate (buf)
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_OOM"
      receipt%error_detail = "out of memory finalizing receipt records"
      status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_detail))
      return
    end if
    receipt%n_records = n_rec
    if (n_rec > 0) receipt%docs = buf(1:n_rec)
    deallocate (buf)

    ! Cross-split leak checks across ALL distinct split pairs (train/val, train/test, val/test).
    ! Demotes the higher-split-id (held-out) colliding document with zero aliasing.
    do i = 1, n_rec
      if (.not. receipt%docs(i)%accepted) cycle
      do j = 1, n_rec
        if (.not. receipt%docs(j)%accepted) cycle
        if (receipt%docs(j)%split_id >= receipt%docs(i)%split_id) cycle
        if (receipt%docs(i)%sha256 == receipt%docs(j)%sha256) then
          s = receipt%docs(i)%split_id
          receipt%n_accepted = receipt%n_accepted - 1
          receipt%bytes_accepted = receipt%bytes_accepted - receipt%docs(i)%n_bytes
          receipt%splits(s)%docs_accepted = receipt%splits(s)%docs_accepted - 1
          receipt%splits(s)%bytes_accepted = receipt%splits(s)%bytes_accepted - receipt%docs(i)%n_bytes
          receipt%docs(i)%reason_code = CP_REASON_DIGEST_COLLISION
          call record_rejection_idx(receipt, i)
          has_digest_col = .true.
          exit
        end if
      end do
    end do

    do i = 1, n_rec
      if (.not. receipt%docs(i)%accepted) cycle
      do j = 1, n_rec
        if (.not. receipt%docs(j)%accepted) cycle
        if (receipt%docs(j)%split_id >= receipt%docs(i)%split_id) cycle
        if (trim(receipt%docs(i)%group_id) == trim(receipt%docs(j)%group_id)) then
          s = receipt%docs(i)%split_id
          receipt%n_accepted = receipt%n_accepted - 1
          receipt%bytes_accepted = receipt%bytes_accepted - receipt%docs(i)%n_bytes
          receipt%splits(s)%docs_accepted = receipt%splits(s)%docs_accepted - 1
          receipt%splits(s)%bytes_accepted = receipt%splits(s)%bytes_accepted - receipt%docs(i)%n_bytes
          receipt%docs(i)%reason_code = CP_REASON_GROUP_COLLISION
          call record_rejection_idx(receipt, i)
          has_group_col = .true.
          exit
        end if
      end do
    end do

    ! Count unique accepted groups per split
    do s = 1, 3
      receipt%splits(s)%unique_groups = 0
      do i = 1, n_rec
        if (.not. receipt%docs(i)%accepted .or. receipt%docs(i)%split_id /= s) cycle
        is_dup = .false.
        do j = 1, i - 1
          if (.not. receipt%docs(j)%accepted .or. receipt%docs(j)%split_id /= s) cycle
          if (trim(receipt%docs(i)%group_id) == trim(receipt%docs(j)%group_id)) then
            is_dup = .true.; exit
          end if
        end do
        if (.not. is_dup) receipt%splits(s)%unique_groups = receipt%splits(s)%unique_groups + 1
      end do
    end do

    ! Deterministic corpus digest over sorted record tuples (no absolute host paths)
    allocate (order(n_rec))
    do i = 1, n_rec
      order(i) = i
    end do
    do i = 2, n_rec
      idx_i = order(i)
      key_i = trim(receipt%docs(idx_i)%split_name) // "|" // trim(receipt%docs(idx_i)%group_id) // &
              "|" // trim(receipt%docs(idx_i)%rel_path)
      j = i - 1
      do while (j >= 1)
        idx_j = order(j)
        key_j = trim(receipt%docs(idx_j)%split_name) // "|" // trim(receipt%docs(idx_j)%group_id) // &
                "|" // trim(receipt%docs(idx_j)%rel_path)
        if (key_j <= key_i) exit
        order(j + 1) = order(j)
        j = j - 1
      end do
      order(j + 1) = idx_i
    end do

    digest_buf = "ft_corpus_v1|" // receipt%manifest_sha256
    do i = 1, n_rec
      idx_i = order(i)
      write (num_buf, '(i0)') receipt%docs(idx_i)%n_bytes
      digest_buf = digest_buf // achar(10) // trim(receipt%docs(idx_i)%split_name) // "|" // &
                   trim(receipt%docs(idx_i)%group_id) // "|" // trim(receipt%docs(idx_i)%rel_path) // &
                   "|" // trim(num_buf) // "|" // receipt%docs(idx_i)%sha256 // "|" // &
                   trim(receipt%docs(idx_i)%reason_name)
    end do
    call ft_sha256_string(digest_buf, receipt%corpus_digest_sha256)
    deallocate (order)

    ! Named error classification (fail closed on any violation)
    if (n_rec == 0 .or. receipt%n_accepted == 0) then
      receipt%validation_status = "failed"
      if (has_digest_col) then
        receipt%error_code = "ERR_DIGEST_COLLISION"
        receipt%error_detail = "exact document digest spans train and held-out split"
      else if (has_group_col) then
        receipt%error_code = "ERR_GROUP_COLLISION"
        receipt%error_detail = "source group_id spans train and held-out split"
      else if (has_utf8_err) then
        receipt%error_code = "ERR_INVALID_UTF8"
        receipt%error_detail = "manifest contains non-UTF-8 document and zero usable docs"
      else if (has_malformed) then
        receipt%error_code = "ERR_MALFORMED_MANIFEST"
        receipt%error_detail = "malformed manifest entries and zero usable docs"
      else
        receipt%error_code = "ERR_EMPTY_SPLIT"
        receipt%error_detail = "manifest yielded zero usable documents"
      end if
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if

    if (has_digest_col) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_DIGEST_COLLISION"
      receipt%error_detail = "exact document digest spans train and held-out split"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_group_col) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_GROUP_COLLISION"
      receipt%error_detail = "source group_id spans train and held-out split"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_malformed) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_MALFORMED_MANIFEST"
      receipt%error_detail = "one or more manifest rows are malformed"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_utf8_err) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_INVALID_UTF8"
      receipt%error_detail = "one or more documents failed strict UTF-8 validation"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_missing) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_MISSING_FILE"
      receipt%error_detail = "one or more manifest files are missing or unreadable"
      status = ft_status_err(FT_ERR_IO, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_oversized) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_OVERSIZED_DOC"
      receipt%error_detail = "one or more documents exceed configured max_doc_bytes"
      status = ft_status_err(FT_ERR_LIMIT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if
    if (has_empty_doc) then
      receipt%validation_status = "failed"
      receipt%error_code = "ERR_EMPTY_DOC"
      receipt%error_detail = "one or more documents are empty or whitespace-only"
      status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
      return
    end if

    if (cfg%require_nonempty_present_splits) then
      do s = 1, 3
        if (receipt%splits(s)%present_in_manifest .and. receipt%splits(s)%docs_accepted == 0) then
          receipt%validation_status = "failed"
          receipt%error_code = "ERR_EMPTY_SPLIT"
          receipt%error_detail = "split '" // trim(cp_split_name(s)) // "' has zero usable documents"
          status = ft_status_err(FT_ERR_FORMAT, trim(receipt%error_code) // ": " // trim(receipt%error_detail))
          return
        end if
      end do
    end if

    receipt%validation_status = "ok"
    receipt%error_code = "NONE"
    receipt%error_detail = ""
  end subroutine cp_validate_manifest

  !> Aggregate per-document scores using exact token-weighted perplexity:
  !>   weighted_ppl = exp(sum(total_nll) / sum(tokens_scored))
  !> Never reports perplexity for a zero denominator (returns ERR_ZERO_DENOMINATOR).
  subroutine cp_aggregate_doc_scores(doc_scores, metrics, status)
    type(cp_doc_score_t), intent(in) :: doc_scores(:)
    type(cp_model_metrics_t), intent(inout) :: metrics
    type(ft_status_t), intent(out) :: status
    integer :: i, n
    real(real64) :: sum_doc_ppl

    status = ft_status_ok()
    n = size(doc_scores)
    if (allocated(metrics%doc_scores)) deallocate (metrics%doc_scores)
    allocate (metrics%doc_scores(n))
    if (n > 0) metrics%doc_scores = doc_scores

    metrics%docs_scored = 0
    metrics%docs_skipped = 0
    metrics%tokens_total = 0_int64
    metrics%tokens_scored = 0_int64
    metrics%tokens_skipped = 0_int64
    metrics%tokens_excluded = 0_int64
    metrics%sum_nll = 0.0_real64
    metrics%mean_nll = 0.0_real64
    metrics%weighted_ppl = 0.0_real64
    metrics%unweighted_mean_doc_ppl = 0.0_real64
    metrics%ppl_valid = .false.
    sum_doc_ppl = 0.0_real64

    do i = 1, n
      metrics%tokens_total = metrics%tokens_total + int(doc_scores(i)%tokens_total, int64)
      if (doc_scores(i)%scored .and. doc_scores(i)%tokens_scored > 0) then
        metrics%docs_scored = metrics%docs_scored + 1
        metrics%tokens_scored = metrics%tokens_scored + int(doc_scores(i)%tokens_scored, int64)
        metrics%tokens_skipped = metrics%tokens_skipped + int(doc_scores(i)%tokens_skipped, int64)
        metrics%sum_nll = metrics%sum_nll + doc_scores(i)%total_nll
        if (doc_scores(i)%doc_ppl > 0.0_real64 .and. ieee_is_finite(doc_scores(i)%doc_ppl)) then
          sum_doc_ppl = sum_doc_ppl + doc_scores(i)%doc_ppl
        else
          sum_doc_ppl = sum_doc_ppl + exp(doc_scores(i)%total_nll / real(doc_scores(i)%tokens_scored, real64))
        end if
      else
        metrics%docs_skipped = metrics%docs_skipped + 1
        metrics%tokens_excluded = metrics%tokens_excluded + int(doc_scores(i)%tokens_excluded, int64)
      end if
    end do

    if (metrics%tokens_scored <= 0_int64) then
      metrics%ran = .true.
      metrics%scoring_status = "zero_denominator"
      metrics%ppl_valid = .false.
      status = ft_status_err(FT_ERR_FORMAT, "ERR_ZERO_DENOMINATOR: zero scored tokens; perplexity undefined")
      return
    end if

    metrics%mean_nll = metrics%sum_nll / real(metrics%tokens_scored, real64)
    metrics%weighted_ppl = exp(metrics%mean_nll)
    if (metrics%docs_scored > 0) then
      metrics%unweighted_mean_doc_ppl = sum_doc_ppl / real(metrics%docs_scored, real64)
    end if
    if (.not. (ieee_is_finite(metrics%sum_nll) .and. &
               ieee_is_finite(metrics%weighted_ppl) .and. &
               ieee_is_finite(metrics%unweighted_mean_doc_ppl))) then
      metrics%ppl_valid = .false.
      metrics%scoring_status = "non_finite"
      status = ft_status_err(FT_ERR_FORMAT, "ERR_NON_FINITE_PPL: aggregated perplexity is non-finite")
      return
    end if
    metrics%ran = .true.
    metrics%ppl_valid = .true.
    if (metrics%is_stub) then
      metrics%scoring_status = "stub_unverified"
    else
      metrics%scoring_status = "scored"
    end if
  end subroutine cp_aggregate_doc_scores

  function compute_tokenizer_digest(tok) result(hex)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=64) :: hex
    character(len=:), allocatable :: acc, piece
    character(len=32) :: vbuf
    type(ft_status_t) :: tst
    integer :: i, limit_n, nv

    nv = int(tok%vocab_size)
    write (vbuf, '(i0,"|",i0,"|",i0)') nv, tok%bos_id, tok%eos_id
    if (allocated(tok%model_name)) then
      acc = trim(tok%model_name) // "|" // trim(vbuf)
    else
      acc = "unknown|" // trim(vbuf)
    end if
    limit_n = min(nv, 512)
    do i = 0, limit_n - 1
      call ft_tokenizer_token_text(tok, int(i, int32), piece, tst)
      if (ft_is_ok(tst) .and. allocated(piece)) acc = acc // "|" // piece
    end do
    if (nv > 512) then
      do i = nv - 64, nv - 1
        call ft_tokenizer_token_text(tok, int(i, int32), piece, tst)
        if (ft_is_ok(tst) .and. allocated(piece)) acc = acc // "|" // piece
      end do
    end if
    call ft_sha256_string(acc, hex)
  end function compute_tokenizer_digest

  !> Score an already-validated receipt's target split against an explicit BYO GGUF.
  !> Scores every accepted document as an independent sequence (KV reset per doc)
  !> and aggregates as exp(sum_nll / sum_scored_tokens).
  subroutine cp_score_gguf(manifest_path, gguf_path, policy, receipt, status)
    character(len=*), intent(in) :: manifest_path, gguf_path
    type(cp_score_policy_t), intent(in) :: policy
    type(cp_receipt_t), intent(inout) :: receipt
    type(ft_status_t), intent(out) :: status

    integer :: target_sid, n_target, i, k, n_tok
    character(len=:), allocatable :: base_dir, full_path, text_str
    integer(int8), allocatable :: raw(:)
    integer(int64) :: fsz
    logical :: d_exists, d_over
    type(ft_gguf_info_t) :: ginfo
    type(ft_tokenizer_t) :: tok
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer(int32), allocatable :: ids(:)
    type(ft_ppl_result_t) :: ppl_res
    type(cp_doc_score_t), allocatable :: scores(:)
    type(ft_status_t) :: st_local

    status = ft_status_ok()
    if (trim(receipt%validation_status) /= "ok") then
      status = ft_status_err(FT_ERR_INVALID_ARG, "ERR_PREFLIGHT_FAILED: refusing to load model on failed manifest")
      return
    end if
    target_sid = cp_parse_split(policy%target_split)
    if (target_sid == CP_SPLIT_NONE) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "ERR_INVALID_SPLIT: target split must be train, val, or test")
      return
    end if
    if (receipt%splits(target_sid)%docs_accepted <= 0) then
      status = ft_status_err(FT_ERR_FORMAT, "ERR_EMPTY_SPLIT: target scoring split has zero accepted documents")
      return
    end if

    receipt%metrics = cp_model_metrics_t()
    receipt%metrics%is_stub = .false.
    receipt%metrics%scoring_split = trim(policy%target_split)
    receipt%metrics%add_bos = policy%add_bos
    receipt%metrics%ctx_len = max(policy%ctx_len, 4)
    receipt%metrics%stride = max(1, min(policy%stride, receipt%metrics%ctx_len - 1))

    call ft_sha256_file(gguf_path, receipt%metrics%model_sha256, status)
    if (.not. ft_is_ok(status)) return

    call ft_gguf_inspect(gguf_path, ginfo, status)
    if (.not. ft_is_ok(status)) return

    call ft_tokenizer_load_gguf(ginfo, tok, status)
    if (.not. ft_is_ok(status)) then
      call ft_gguf_free(ginfo); return
    end if
    if (allocated(tok%model_name)) then
      receipt%metrics%tokenizer_model = trim(tok%model_name)
    else
      receipt%metrics%tokenizer_model = "unknown"
    end if
    receipt%metrics%tokenizer_vocab_size = int(tok%vocab_size)
    receipt%metrics%tokenizer_sha256 = compute_tokenizer_digest(tok)

    call ft_model_load(gguf_path, model, status)
    call ft_gguf_free(ginfo)
    if (.not. ft_is_ok(status)) then
      call ft_tokenizer_free(tok); return
    end if
    receipt%metrics%model_arch = trim(model%hp%arch)
    receipt%metrics%ctx_len = min(receipt%metrics%ctx_len, max(4, model%hp%n_ctx))
    receipt%metrics%stride = max(1, min(receipt%metrics%stride, receipt%metrics%ctx_len - 1))

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                          receipt%metrics%ctx_len, status, kv_type=FT_KV_F32)
    if (.not. ft_is_ok(status)) then
      call ft_model_free(model); call ft_tokenizer_free(tok); return
    end if
    call ft_workspace_init(ws, model%hp, status)
    if (.not. ft_is_ok(status)) then
      call ft_kv_cache_free(kv); call ft_model_free(model); call ft_tokenizer_free(tok); return
    end if

    n_target = receipt%splits(target_sid)%docs_accepted
    allocate (scores(n_target))
    base_dir = dirname_of(manifest_path)
    k = 0
    do i = 1, receipt%n_records
      if (.not. receipt%docs(i)%accepted .or. receipt%docs(i)%split_id /= target_sid) cycle
      k = k + 1
      scores(k) = cp_doc_score_t()
      scores(k)%doc_index = i
      scores(k)%rel_path = receipt%docs(i)%rel_path

      full_path = join_path(base_dir, receipt%docs(i)%rel_path)
      call read_bounded_file(full_path, max(receipt%docs(i)%n_bytes + 1_int64, 1024_int64), &
                             raw, fsz, d_exists, d_over, st_local)
      if (.not. d_exists .or. d_over .or. .not. ft_is_ok(st_local)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv)
        call ft_model_free(model); call ft_tokenizer_free(tok)
        status = ft_status_err(FT_ERR_IO, "ERR_DOC_CHANGED: failed re-reading validated document")
        return
      end if
      block
        character(len=64) :: recheck_sha
        call ft_sha256_bytes(raw, recheck_sha)
        if (recheck_sha /= receipt%docs(i)%sha256) then
          deallocate (raw)
          call ft_workspace_free(ws); call ft_kv_cache_free(kv)
          call ft_model_free(model); call ft_tokenizer_free(tok)
          status = ft_status_err(FT_ERR_FORMAT, "ERR_DIGEST_MISMATCH: document bytes changed after preflight")
          return
        end if
      end block

      allocate (character(len=int(fsz)) :: text_str)
      block
        integer :: bi
        do bi = 1, int(fsz)
          text_str(bi:bi) = char(iand(int(raw(bi)), 255))
        end do
      end block
      deallocate (raw)

      call ft_tokenizer_encode(tok, text_str, policy%add_bos, .false., ids, st_local)
      deallocate (text_str)
      if (.not. ft_is_ok(st_local)) then
        scores(k)%scored = .false.
        cycle
      end if
      n_tok = size(ids)
      scores(k)%tokens_total = n_tok
      if (n_tok < 2) then
        scores(k)%scored = .false.
        scores(k)%tokens_excluded = n_tok
        deallocate (ids)
        cycle
      end if

      call ft_eval_perplexity(model, kv, ws, ids, fsz, ppl_res, st_local, &
                              stride=receipt%metrics%stride, use_opt=policy%use_opt, &
                              use_par=policy%use_par, deterministic=policy%deterministic)
      deallocate (ids)
      if (.not. ft_is_ok(st_local) .or. ppl_res%n_tokens_eval <= 0) then
        scores(k)%scored = .false.
        scores(k)%tokens_excluded = n_tok
        cycle
      end if

      scores(k)%scored = .true.
      scores(k)%tokens_scored = ppl_res%n_tokens_eval
      scores(k)%tokens_skipped = max(0, n_tok - ppl_res%n_tokens_eval)
      scores(k)%tokens_excluded = 0
      scores(k)%total_nll = ppl_res%total_nll
      scores(k)%doc_ppl = ppl_res%perplexity
      receipt%metrics%utf8_bytes_scored = receipt%metrics%utf8_bytes_scored + fsz
    end do

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call ft_tokenizer_free(tok)

    call cp_aggregate_doc_scores(scores, receipt%metrics, status)
    deallocate (scores)
  end subroutine cp_score_gguf

  pure function i64_str(v) result(s)
    integer(int64), intent(in) :: v
    character(len=:), allocatable :: s
    character(len=32) :: buf
    write (buf, '(i0)') v
    s = trim(buf)
  end function i64_str

  pure function i32_str(v) result(s)
    integer, intent(in) :: v
    character(len=:), allocatable :: s
    character(len=32) :: buf
    write (buf, '(i0)') v
    s = trim(buf)
  end function i32_str

  !> Format a stable, deterministic JSON receipt with NO volatile timestamps,
  !> NO absolute host paths, and NO raw document text.
  function cp_format_receipt_json(receipt) result(json)
    type(cp_receipt_t), intent(in) :: receipt
    character(len=:), allocatable :: json
    integer :: s, r, i

    json = '{"schema":"' // trim(receipt%schema) // '"' // &
           ',"validation_status":"' // trim(receipt%validation_status) // '"' // &
           ',"error_code":"' // trim(receipt%error_code) // '"' // &
           ',"error_detail":"' // ft_json_escape(trim(receipt%error_detail)) // '"' // &
           ',"manifest_sha256":"' // trim(receipt%manifest_sha256) // '"' // &
           ',"corpus_digest_sha256":"' // trim(receipt%corpus_digest_sha256) // '"' // &
           ',"scope_note":"validates_tsv_utf8_size_nonempty_exact_digest_and_group_id_only"' // &
           ',"totals":{"records":' // i32_str(receipt%n_records) // &
           ',"accepted":' // i32_str(receipt%n_accepted) // &
           ',"rejected":' // i32_str(receipt%n_rejected) // &
           ',"bytes_accepted":' // i64_str(receipt%bytes_accepted) // &
           ',"bytes_rejected":' // i64_str(receipt%bytes_rejected) // '}'

    json = json // ',"splits":{'
    do s = 1, 3
      if (s > 1) json = json // ','
      json = json // '"' // trim(cp_split_name(s)) // '":{' // &
             '"present":' // trim(merge("true ", "false", receipt%splits(s)%present_in_manifest)) // &
             ',"docs_accepted":' // i32_str(receipt%splits(s)%docs_accepted) // &
             ',"docs_rejected":' // i32_str(receipt%splits(s)%docs_rejected) // &
             ',"bytes_accepted":' // i64_str(receipt%splits(s)%bytes_accepted) // &
             ',"bytes_rejected":' // i64_str(receipt%splits(s)%bytes_rejected) // &
             ',"unique_groups":' // i32_str(receipt%splits(s)%unique_groups) // &
             ',"rejections":{'
      do r = 1, CP_N_REASONS
        if (r > 1) json = json // ','
        json = json // '"' // trim(cp_reason_name(r)) // '":{"docs":' // &
               i32_str(receipt%splits(s)%reject_by_reason(r)) // ',"bytes":' // &
               i64_str(receipt%splits(s)%reject_bytes_by_reason(r)) // '}'
      end do
      json = json // '}}'
    end do
    json = json // '}'

    json = json // ',"files":['
    if (allocated(receipt%docs)) then
      do i = 1, min(receipt%n_records, size(receipt%docs))
        if (i > 1) json = json // ','
        json = json // '{"line":' // i32_str(receipt%docs(i)%line_no) // &
               ',"split":"' // ft_json_escape(trim(receipt%docs(i)%split_name)) // '"' // &
               ',"group_id":"' // ft_json_escape(trim(receipt%docs(i)%group_id)) // '"' // &
               ',"rel_path":"' // ft_json_escape(trim(receipt%docs(i)%rel_path)) // '"' // &
               ',"bytes":' // i64_str(receipt%docs(i)%n_bytes) // &
               ',"sha256":"' // trim(receipt%docs(i)%sha256) // '"' // &
               ',"accepted":' // trim(merge("true ", "false", receipt%docs(i)%accepted)) // &
               ',"reason":"' // trim(receipt%docs(i)%reason_name) // '"}'
      end do
    end if
    json = json // ']'

    if (.not. receipt%metrics%ran) then
      json = json // ',"model_metrics":"not_run"}'
    else
      json = json // ',"model_metrics":{' // &
             '"status":"' // trim(receipt%metrics%scoring_status) // '"' // &
             ',"is_stub":' // trim(merge("true ", "false", receipt%metrics%is_stub)) // &
             ',"model_sha256":"' // trim(receipt%metrics%model_sha256) // '"' // &
             ',"model_arch":"' // ft_json_escape(trim(receipt%metrics%model_arch)) // '"' // &
             ',"tokenizer_model":"' // ft_json_escape(trim(receipt%metrics%tokenizer_model)) // '"' // &
             ',"tokenizer_vocab_size":' // i32_str(receipt%metrics%tokenizer_vocab_size) // &
             ',"tokenizer_sha256":"' // trim(receipt%metrics%tokenizer_sha256) // '"' // &
             ',"scoring_split":"' // trim(receipt%metrics%scoring_split) // '"' // &
             ',"add_bos":' // trim(merge("true ", "false", receipt%metrics%add_bos)) // &
             ',"ctx_len":' // i32_str(receipt%metrics%ctx_len) // &
             ',"stride":' // i32_str(receipt%metrics%stride) // &
             ',"docs_scored":' // i32_str(receipt%metrics%docs_scored) // &
             ',"docs_skipped":' // i32_str(receipt%metrics%docs_skipped) // &
             ',"tokens_total":' // i64_str(receipt%metrics%tokens_total) // &
             ',"tokens_scored":' // i64_str(receipt%metrics%tokens_scored) // &
             ',"tokens_skipped":' // i64_str(receipt%metrics%tokens_skipped) // &
             ',"tokens_excluded":' // i64_str(receipt%metrics%tokens_excluded) // &
             ',"sum_nll":' // ft_json_real64(receipt%metrics%sum_nll)
      if (receipt%metrics%ppl_valid) then
        json = json // ',"mean_nll":' // ft_json_real64(receipt%metrics%mean_nll) // &
               ',"weighted_perplexity":' // ft_json_real64(receipt%metrics%weighted_ppl) // &
               ',"unweighted_mean_doc_ppl":' // ft_json_real64(receipt%metrics%unweighted_mean_doc_ppl) // '}}'
      else
        json = json // ',"weighted_perplexity":"not_computed"}}'
      end if
    end if
  end function cp_format_receipt_json

  subroutine cp_print_receipt_summary(receipt)
    type(cp_receipt_t), intent(in) :: receipt
    integer :: s, r
    print '(a)', repeat("=", 78)
    print '(a)', "FORTRANSFORMER CORPUS PREFLIGHT & EVALUATION RECEIPT (Issue #52)"
    print '(a)', repeat("=", 78)
    print '(a,a,a,a)', "  status         ", trim(receipt%validation_status), &
                       "   error=", trim(receipt%error_code)
    if (len_trim(receipt%error_detail) > 0) then
      print '(a,a)', "  detail         ", trim(receipt%error_detail)
    end if
    print '(a,a)', "  manifest_sha   ", receipt%manifest_sha256
    print '(a,a)', "  corpus_digest  ", receipt%corpus_digest_sha256
    print '(a,i0,a,i0,a,i0,a,i0,a,i0,a)', "  totals         records=", receipt%n_records, &
          "  accepted=", receipt%n_accepted, " (", receipt%bytes_accepted, " B)  rejected=", &
          receipt%n_rejected, " (", receipt%bytes_rejected, " B)"
    do s = 1, 3
      if (.not. receipt%splits(s)%present_in_manifest) cycle
      print '(a,a6,a,i0,a,i0,a,i0,a,i0)', "  split ", trim(cp_split_name(s)), &
            "   accepted=", receipt%splits(s)%docs_accepted, " (", receipt%splits(s)%bytes_accepted, &
            " B)  rejected=", receipt%splits(s)%docs_rejected, "  groups=", receipt%splits(s)%unique_groups
      do r = 1, CP_N_REASONS
        if (receipt%splits(s)%reject_by_reason(r) > 0) then
          print '(a,a,a,i0,a,i0,a)', "    reject ", trim(cp_reason_name(r)), ": docs=", &
                receipt%splits(s)%reject_by_reason(r), " (", &
                receipt%splits(s)%reject_bytes_by_reason(r), " B)"
        end if
      end do
    end do
    if (.not. receipt%metrics%ran) then
      print '(a)', "  model_metrics  not_run"
    else
      print '(a,a,a,a)', "  model_metrics  status=", trim(receipt%metrics%scoring_status), &
                         "   split=", trim(receipt%metrics%scoring_split)
      print '(a,a,a,a)', "  model_sha256   ", receipt%metrics%model_sha256, &
                         "   arch=", trim(receipt%metrics%model_arch)
      print '(a,a,a,i0,a,a)', "  tokenizer      ", trim(receipt%metrics%tokenizer_model), &
                              "   vocab=", receipt%metrics%tokenizer_vocab_size, &
                              "   sha=", receipt%metrics%tokenizer_sha256(1:16)
      print '(a,i0,a,i0,a,i0,a,i0,a,i0)', "  tokens         scored=", receipt%metrics%tokens_scored, &
            "  skipped=", receipt%metrics%tokens_skipped, "  excluded=", receipt%metrics%tokens_excluded, &
            "  docs_scored=", receipt%metrics%docs_scored, "  docs_skipped=", receipt%metrics%docs_skipped
      if (receipt%metrics%ppl_valid) then
        print '(a,f10.4,a,f10.4,a,f10.4,a)', "  perplexity     weighted=", receipt%metrics%weighted_ppl, &
              "  sum_nll=", receipt%metrics%sum_nll, &
              "  (unweighted_doc_mean=", receipt%metrics%unweighted_mean_doc_ppl, ")"
      else
        print '(a)', "  perplexity     not_computed (zero denominator)"
      end if
    end if
    print '(a)', repeat("=", 78)
  end subroutine cp_print_receipt_summary

  !> Write pure-Fortran synthetic corpus files and valid manifest to work_dir.
  !> Keeps fixture truth completely separate from scored document text.
  subroutine cp_write_synthetic_fixtures(work_dir, valid_manifest, status)
    character(len=*), intent(in) :: work_dir
    character(len=:), allocatable, intent(out) :: valid_manifest
    type(ft_status_t), intent(out) :: status
    character(len=1), parameter :: TAB = achar(9)
    integer :: u, ios

    status = ft_status_ok()

    ! 1. Valid training doc
    call write_text_file(join_path(work_dir, "train_g1_a.txt"), &
      "hello world from fortran corpus preflight training document one." // achar(10), status)
    if (.not. ft_is_ok(status)) return

    ! 2. Valid short held-out test doc (unequal length: short)
    call write_text_file(join_path(work_dir, "test_short.txt"), &
      "hello world." // achar(10), status)
    if (.not. ft_is_ok(status)) return

    ! 3. Valid long held-out test doc (unequal length: long, distinct group_id)
    call write_text_file(join_path(work_dir, "test_long.txt"), &
      "hello world hello world hello world hello world " // &
      "the numerical kernel agrees with the reference specification across every step " // &
      "and reports deterministic token weighted perplexity without averaging document ratios." // achar(10), status)
    if (.not. ft_is_ok(status)) return

    ! 4. Valid manifest combining train + unequal-length held-out test pair
    valid_manifest = join_path(work_dir, "manifest_valid.tsv")
    open (newunit=u, file=valid_manifest, status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot write synthetic valid manifest")
      return
    end if
    write (u, '(a)') "# Synthetic valid corpus manifest (Issue #52)"
    write (u, '(a)') "split" // TAB // "group_id" // TAB // "rel_path"
    write (u, '(a)') "train" // TAB // "grp_train_01" // TAB // "train_g1_a.txt"
    write (u, '(a)') "test"  // TAB // "grp_test_short" // TAB // "test_short.txt"
    write (u, '(a)') "test"  // TAB // "grp_test_long"  // TAB // "test_long.txt"
    close (u)
  end subroutine cp_write_synthetic_fixtures

  subroutine write_text_file(path, text, status)
    character(len=*), intent(in) :: path, text
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, i
    integer(int8), allocatable :: b(:)
    status = ft_status_ok()
    allocate (b(len(text)))
    do i = 1, len(text)
      b(i) = u8_to_i8(iachar(text(i:i)))
    end do
    open (newunit=u, file=trim(path), access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      deallocate (b)
      status = ft_status_err(FT_ERR_IO, "cannot write fixture file: " // trim(path))
      return
    end if
    if (size(b) > 0) write (u, iostat=ios) b
    close (u)
    deallocate (b)
    if (ios /= 0) status = ft_status_err(FT_ERR_IO, "write error on fixture file: " // trim(path))
  end subroutine write_text_file

end module corpus_preflight
