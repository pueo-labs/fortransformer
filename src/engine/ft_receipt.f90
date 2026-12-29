!> A text record of one generation that another person can repeat.
!> It holds the model digest, token IDs, seed, sampler, cache and path settings,
!> compiler, and one SHA-256 over the raw logit bits at each step. Real settings
!> are stored as binary32 bit patterns so that reading them back is exact.
!> Token IDs can be decoded back to text by anyone with the same model.
!> A matching digest shows that two runs agree. It says nothing about whether
!> an answer is right and is not a signature.
module ft_receipt
  use ft_kinds, only: int8, int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_IO, FT_ERR_FORMAT
  use ft_sha256, only: ft_sha256_bytes, ft_compiler_version_str, ft_compiler_options_str
  use ft_sampler, only: ft_sampler_params_t
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0
  implicit none
  private

  public :: ft_receipt_t, ft_receipt_step_t, ft_receipt_diff_t
  public :: ft_receipt_begin, ft_receipt_add, ft_receipt_write, ft_receipt_read
  public :: ft_receipt_compare, ft_receipt_flags
  public :: FT_RECEIPT_SAME_BITS, FT_RECEIPT_SAME_TOKENS, FT_RECEIPT_DIFFERENT
  public :: FT_RUN_KIND_AGENT, FT_RUN_KIND_TEAM
  public :: FT_RUN_DIVERGE_NONE, FT_RUN_DIVERGE_MODEL, FT_RUN_DIVERGE_TOOL, &
            FT_RUN_DIVERGE_FILE, FT_RUN_DIVERGE_BOARD
  public :: ft_run_step_receipt_t, ft_board_digest_t, ft_run_receipt_t, ft_run_receipt_diff_t
  public :: ft_receipt_is_run_file, ft_run_receipt_init, ft_run_receipt_add_step, &
            ft_run_receipt_add_post, ft_run_receipt_write, ft_run_receipt_read, &
            ft_run_receipt_diverge_name

  integer, parameter :: FT_RECEIPT_SAME_BITS = 0   !! every logit digest matches
  integer, parameter :: FT_RECEIPT_SAME_TOKENS = 1 !! logits differ, tokens match
  integer, parameter :: FT_RECEIPT_DIFFERENT = 2   !! tokens differ

  integer, parameter :: FT_RUN_KIND_AGENT = 1
  integer, parameter :: FT_RUN_KIND_TEAM = 2

  integer, parameter :: FT_RUN_DIVERGE_NONE = 0
  integer, parameter :: FT_RUN_DIVERGE_MODEL = 1
  integer, parameter :: FT_RUN_DIVERGE_TOOL = 2
  integer, parameter :: FT_RUN_DIVERGE_FILE = 3
  integer, parameter :: FT_RUN_DIVERGE_BOARD = 4

  integer, parameter :: LINE_MAX = 2048
  integer, parameter :: TOKEN_LIMIT = 1048576
  integer, parameter :: RUN_STEP_LIMIT = 256
  integer, parameter :: RUN_POST_LIMIT = 256
  integer(int64), parameter :: MAX_FILE_BYTES = 134217728_int64
  character(len=*), parameter :: MAGIC = "fortransformer receipt 1"
  character(len=*), parameter :: RUN_MAGIC = "fortransformer run-receipt 1"
  character(len=*), parameter :: SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-=+_,."
  character(len=4), parameter :: KV_NAMES(0:2) = ["f32 ", "f16 ", "q8_0"]

  type :: ft_receipt_step_t
    integer(int32) :: token = -1_int32
    character(len=64) :: digest = ""
    real(real32) :: top1 = 0.0_real32 !! largest logit
    real(real32) :: top2 = 0.0_real32 !! second largest logit
  end type ft_receipt_step_t

  type :: ft_receipt_t
    character(len=:), allocatable :: compiler
    character(len=:), allocatable :: options
    character(len=64) :: model_sha256 = ""
    integer(int32) :: kv_type = FT_KV_F32
    logical :: use_opt = .false.
    logical :: use_par = .false.
    logical :: deterministic = .false.
    integer(int64) :: seed = 0_int64
    type(ft_sampler_params_t) :: sampler
    integer(int32), allocatable :: prompt(:)
    integer :: n_steps = 0
    type(ft_receipt_step_t), allocatable :: steps(:)
  end type ft_receipt_t

  type :: ft_receipt_diff_t
    integer :: outcome = FT_RECEIPT_SAME_BITS
    integer :: compared = 0      !! steps present in both runs
    integer :: same_digests = 0  !! compared steps with equal logits before a token differs
    integer :: bits_step = 0     !! first step with different logits, or 0
    integer :: token_step = 0    !! first step with different tokens, or 0
  end type ft_receipt_diff_t

  !> One recorded model turn inside an agent or team run, plus optional tool and file digests.
  type :: ft_run_step_receipt_t
    integer :: round = 0
    integer :: step_num = 0
    character(len=:), allocatable :: role
    integer :: reused_prefix = 0
    type(ft_receipt_t) :: model_step
    logical :: has_tool = .false.
    logical :: tool_ok = .false.
    character(len=:), allocatable :: tool_name
    character(len=:), allocatable :: tool_args_json
    character(len=64) :: tool_result_sha256 = ""
    logical :: has_file = .false.
    character(len=:), allocatable :: file_path
    character(len=64) :: file_sha256 = ""
  end type ft_run_step_receipt_t

  !> Digest of one team blackboard entry.
  type :: ft_board_digest_t
    integer :: seq = 0
    integer :: round = 0
    character(len=:), allocatable :: author
    character(len=:), allocatable :: key
    character(len=64) :: value_sha256 = ""
  end type ft_board_digest_t

  !> Complete multi-step receipt for an agent or team run.
  type :: ft_run_receipt_t
    integer :: run_kind = FT_RUN_KIND_AGENT
    character(len=:), allocatable :: compiler
    character(len=:), allocatable :: options
    character(len=64) :: model_sha256 = ""
    integer(int32) :: kv_type = FT_KV_F32
    logical :: use_opt = .false.
    logical :: use_par = .false.
    logical :: deterministic = .false.
    integer(int64) :: seed = 0_int64
    logical :: allow_files = .true.
    integer(int32) :: stop_reason = 0_int32
    integer :: n_steps = 0
    type(ft_run_step_receipt_t), allocatable :: steps(:)
    integer :: n_posts = 0
    type(ft_board_digest_t), allocatable :: posts(:)
  end type ft_run_receipt_t

  !> Replay comparison summary across model steps, deterministic tools, files and board posts.
  type :: ft_run_receipt_diff_t
    integer :: outcome = FT_RECEIPT_SAME_BITS
    integer :: divergence_kind = FT_RUN_DIVERGE_NONE
    integer :: model_steps_checked = 0
    integer :: tokens_compared = 0
    integer :: same_digests = 0
    integer :: tool_calls_checked = 0
    integer :: files_checked = 0
    integer :: posts_checked = 0
    integer :: first_step = 0
    integer :: first_round = 0
    integer :: first_token = 0
    character(len=:), allocatable :: first_role
    character(len=:), allocatable :: first_tool
    character(len=:), allocatable :: detail
  end type ft_run_receipt_diff_t

contains

  !> Start a record. Steps are added by the generator while it runs.
  subroutine ft_receipt_begin(r, model_sha256, prompt, max_steps, seed, sampler, kv_type, &
                              use_opt, use_par, deterministic, status)
    type(ft_receipt_t), intent(out) :: r
    character(len=*), intent(in) :: model_sha256
    integer(int32), contiguous, intent(in) :: prompt(:)
    integer, intent(in) :: max_steps
    integer(int64), intent(in) :: seed
    type(ft_sampler_params_t), intent(in) :: sampler
    integer(int32), intent(in) :: kv_type
    logical, intent(in) :: use_opt, use_par, deterministic
    type(ft_status_t), intent(out) :: status
    integer :: rc

    if (.not. is_hex(model_sha256, 64) .or. size(prompt) < 1 .or. max_steps < 1 .or. &
        kv_type < FT_KV_F32 .or. kv_type > FT_KV_Q8_0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "a receipt needs a model digest, a prompt, a step and a cache type")
      return
    end if
    if (size(prompt) > TOKEN_LIMIT .or. max_steps > TOKEN_LIMIT) then
      status = ft_status_err(FT_ERR_LIMIT, "too many tokens for a receipt")
      return
    end if
    allocate (r%prompt(size(prompt)), r%steps(max_steps), stat=rc)
    if (rc /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the receipt")
      return
    end if
    r%compiler = printable(ft_compiler_version_str())
    r%options = ft_receipt_flags(ft_compiler_options_str())
    r%model_sha256 = model_sha256
    r%prompt = prompt
    r%seed = seed
    r%sampler = sampler
    r%kv_type = kv_type
    r%use_opt = use_opt
    r%use_par = use_par
    r%deterministic = deterministic
    status = ft_status_ok()
  end subroutine ft_receipt_begin

  !> Record the logits a token was chosen from. Extra steps are ignored.
  subroutine ft_receipt_add(r, logits, token)
    type(ft_receipt_t), intent(inout) :: r
    real(real32), contiguous, intent(in) :: logits(:)
    integer(int32), intent(in) :: token
    integer(int8), allocatable :: bytes(:)
    integer(int32) :: word, part
    integer :: i, j
    real(real32) :: a, b

    if (.not. allocated(r%steps)) return
    if (r%n_steps >= size(r%steps) .or. size(logits) < 1) return
    allocate (bytes(4 * size(logits)))
    a = -huge(a)
    b = -huge(b)
    do i = 1, size(logits)
      word = transfer(logits(i), word)
      do j = 0, 3
        part = ibits(word, 8 * j, 8)
        if (part > 127_int32) part = part - 256_int32
        bytes(4 * i - 3 + j) = int(part, int8)
      end do
      if (logits(i) > a) then
        b = a
        a = logits(i)
      else if (logits(i) > b) then
        b = logits(i)
      end if
    end do
    r%n_steps = r%n_steps + 1
    r%steps(r%n_steps)%token = token
    r%steps(r%n_steps)%top1 = a
    r%steps(r%n_steps)%top2 = b
    call ft_sha256_bytes(bytes, r%steps(r%n_steps)%digest)
  end subroutine ft_receipt_add

  !> Compare up to the first different token. Later logits follow different text.
  pure subroutine ft_receipt_compare(a, b, d)
    type(ft_receipt_t), intent(in) :: a, b
    type(ft_receipt_diff_t), intent(out) :: d
    integer :: i

    if (.not. allocated(a%steps) .or. .not. allocated(b%steps)) then
      d%outcome = FT_RECEIPT_DIFFERENT
      d%token_step = 1
      return
    end if
    do i = 1, min(a%n_steps, b%n_steps)
      d%compared = i
      if (a%steps(i)%digest == b%steps(i)%digest) then
        d%same_digests = d%same_digests + 1
      else if (d%bits_step == 0) then
        d%bits_step = i
      end if
      if (a%steps(i)%token /= b%steps(i)%token) then
        d%token_step = i
        exit
      end if
    end do
    if (d%token_step == 0 .and. a%n_steps /= b%n_steps) d%token_step = min(a%n_steps, b%n_steps) + 1
    if (d%token_step > 0) then
      d%outcome = FT_RECEIPT_DIFFERENT
    else if (d%bits_step > 0) then
      d%outcome = FT_RECEIPT_SAME_TOKENS
    end if
  end subroutine ft_receipt_compare

  !> Keep compiler switches and drop anything that can hold a path or a name.
  pure function ft_receipt_flags(options) result(kept)
    character(len=*), intent(in) :: options
    character(len=:), allocatable :: kept
    integer :: i, j
    logical :: skip

    kept = ""
    skip = .false.
    i = 1
    do while (i <= len(options))
      if (options(i:i) == " ") then
        i = i + 1
        cycle
      end if
      j = scan(options(i:), " ")
      j = merge(len(options), i + j - 2, j == 0)
      associate (word => options(i:j))
        if (skip) then
          skip = .false.
        else if (verify(word, SAFE) > 0) then
          continue
        else if (word == "-I" .or. word == "-J" .or. word == "-D" .or. word == "-o" .or. &
                 word == "-module" .or. word == "-module-dir" .or. word == "-L" .or. word == "-iquote") then
          skip = .true.
        else if (any(word(1:min(2, len(word))) == ["-O", "-f", "-m", "-s", "-g", "-p", "-t", "-a"])) then
          if (len(kept) + len(word) < LINE_MAX / 2) kept = trim(kept // " " // word)
        end if
      end associate
      i = j + 1
    end do
    kept = trim(adjustl(kept))
    if (len(kept) == 0) kept = "none"
  end function ft_receipt_flags

  !> Create a new file. An existing one is never replaced.
  subroutine ft_receipt_write(path, r, status)
    character(len=*), intent(in) :: path
    type(ft_receipt_t), intent(in) :: r
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, i, n_bias

    if (.not. allocated(r%prompt) .or. .not. allocated(r%steps) .or. .not. allocated(r%compiler) .or. &
        .not. allocated(r%options) .or. r%n_steps < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "the receipt has no recorded steps")
      return
    end if
    open (newunit=u, file=path, status="new", action="write", form="formatted", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot create receipt, or it already exists: " // trim(path))
      return
    end if
    n_bias = 0
    if (allocated(r%sampler%bias_ids)) n_bias = size(r%sampler%bias_ids)
    associate (s => r%sampler)
      call put(MAGIC)
      call put("compiler " // r%compiler)
      call put("options " // r%options)
      call put("model_sha256 " // r%model_sha256)
      call put("kv " // trim(KV_NAMES(r%kv_type)))
      call put("path " // path_name(r%use_opt, r%use_par))
      call put("deterministic " // merge("yes", "no ", r%deterministic))
      if (ios == 0) write (u, '(a,i0)', iostat=ios) "seed ", r%seed
      call put_real("temperature", s%temperature)
      call put_int("top_k", s%top_k)
      call put_real("top_p", s%top_p)
      call put_real("min_p", s%min_p)
      call put_real("repeat_penalty", s%repeat_penalty)
      call put_real("presence_penalty", s%presence_penalty)
      call put_real("frequency_penalty", s%frequency_penalty)
      call put_int("repeat_last_n", s%repeat_last_n)
      call put("gumbel " // merge("yes", "no ", s%use_gumbel))
      call put_real("dry_multiplier", s%dry_multiplier)
      call put_real("dry_base", s%dry_base)
      call put_int("dry_allowed_length", s%dry_allowed_length)
      call put_int("dry_penalty_last_n", s%dry_penalty_last_n)
      call put_real("xtc_probability", s%xtc_probability)
      call put_real("xtc_threshold", s%xtc_threshold)
      call put_real("top_n_sigma", s%top_n_sigma)
      call put_real("typical_p", s%typical_p)
      call put_real("mirostat_tau", s%mirostat_tau)
      call put_real("mirostat_eta", s%mirostat_eta)
      call put_int("bias", n_bias)
      do i = 1, n_bias
        if (ios == 0) write (u, '(i0,1x,a)', iostat=ios) s%bias_ids(i), hex(s%bias_vals(i))
      end do
    end associate
    call put_int("prompt", size(r%prompt))
    do i = 1, size(r%prompt)
      if (ios == 0) write (u, '(i0)', iostat=ios) r%prompt(i)
    end do
    call put_int("steps", r%n_steps)
    do i = 1, r%n_steps
      if (ios == 0) write (u, '(i0,1x,a,1x,a,1x,a)', iostat=ios) r%steps(i)%token, r%steps(i)%digest, &
        hex(r%steps(i)%top1), hex(r%steps(i)%top2)
    end do
    call put("end")
    if (ios == 0) then
      close (u, iostat=ios)
    else
      close (u, iostat=i)
    end if
    if (ios == 0) then
      status = ft_status_ok()
    else
      status = ft_status_err(FT_ERR_IO, "could not finish writing the receipt: " // trim(path))
    end if
  contains
    subroutine put(line)
      character(len=*), intent(in) :: line
      if (ios == 0) write (u, '(a)', iostat=ios) trim(line)
    end subroutine put
    subroutine put_int(key, v)
      character(len=*), intent(in) :: key
      integer, intent(in) :: v
      if (ios == 0) write (u, '(a,1x,i0)', iostat=ios) key, v
    end subroutine put_int
    subroutine put_real(key, v)
      character(len=*), intent(in) :: key
      real(real32), intent(in) :: v
      if (ios == 0) write (u, '(a,1x,a)', iostat=ios) key, hex(v)
    end subroutine put_real
  end subroutine ft_receipt_write

  !> Read untrusted text. Every line must appear in the written order, counts are
  !> bounded by the file length, and nothing outside printable ASCII is kept.
  subroutine ft_receipt_read(path, r, status)
    character(len=*), intent(in) :: path
    type(ft_receipt_t), intent(out) :: r
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, n, i, sp1, line_no
    integer(int64) :: bytes, v
    character(len=LINE_MAX) :: line
    character(len=:), allocatable :: text
    logical :: ok

    open (newunit=u, file=path, status="old", action="read", form="formatted", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open receipt: " // trim(path))
      return
    end if
    line_no = 0
    ok = .true.
    bytes = -1_int64
    inquire (unit=u, size=bytes, iostat=ios)
    if (ios /= 0 .or. bytes < 1_int64 .or. bytes > MAX_FILE_BYTES) then
      close (u, iostat=ios)
      status = ft_status_err(FT_ERR_LIMIT, "receipt is empty or larger than 128 MiB")
      return
    end if

    call next()
    ok = ok .and. trim(line) == MAGIC
    call get_text("compiler", r%compiler)
    call get_text("options", r%options)
    call get_text("model_sha256", text)
    ok = ok .and. is_hex(text, 64)
    if (ok) r%model_sha256 = text
    call get_text("kv", text)
    n = -1
    do i = 0, 2
      if (text == trim(KV_NAMES(i))) n = i
    end do
    ok = ok .and. n >= 0
    if (ok) r%kv_type = int(n, int32)
    call get_text("path", text)
    ok = ok .and. (text == "ref" .or. text == "opt" .or. text == "par")
    r%use_opt = text == "opt"
    r%use_par = text == "par"
    call get_flag("deterministic", r%deterministic)
    call get_text("seed", text)
    if (ok) call to_int(text, r%seed, ok)
    call get_real("temperature", r%sampler%temperature)
    call get_int("top_k", r%sampler%top_k)
    call get_real("top_p", r%sampler%top_p)
    call get_real("min_p", r%sampler%min_p)
    call get_real("repeat_penalty", r%sampler%repeat_penalty)
    call get_real("presence_penalty", r%sampler%presence_penalty)
    call get_real("frequency_penalty", r%sampler%frequency_penalty)
    call get_int("repeat_last_n", r%sampler%repeat_last_n)
    call get_flag("gumbel", r%sampler%use_gumbel)
    call get_real("dry_multiplier", r%sampler%dry_multiplier)
    call get_real("dry_base", r%sampler%dry_base)
    call get_int("dry_allowed_length", r%sampler%dry_allowed_length)
    call get_int("dry_penalty_last_n", r%sampler%dry_penalty_last_n)
    call get_real("xtc_probability", r%sampler%xtc_probability)
    call get_real("xtc_threshold", r%sampler%xtc_threshold)
    call get_real("top_n_sigma", r%sampler%top_n_sigma)
    call get_real("typical_p", r%sampler%typical_p)
    call get_real("mirostat_tau", r%sampler%mirostat_tau)
    call get_real("mirostat_eta", r%sampler%mirostat_eta)

    call get_count("bias", 11_int64, 0, n)
    if (ok) allocate (r%sampler%bias_ids(n), r%sampler%bias_vals(n), stat=ios)
    if (ok) ok = ios == 0
    do i = 1, n
      if (.not. ok) exit
      call next()
      sp1 = index(line, " ")
      call to_token(line(:sp1 - 1), r%sampler%bias_ids(i))
      call to_real(trim(line(sp1 + 1:)), r%sampler%bias_vals(i))
    end do
    call get_count("prompt", 2_int64, 1, n)
    if (ok) allocate (r%prompt(n), stat=ios)
    if (ok) ok = ios == 0
    do i = 1, n
      if (.not. ok) exit
      call next()
      call to_token(trim(line), r%prompt(i))
    end do
    call get_count("steps", 85_int64, 1, n)
    if (ok) allocate (r%steps(n), stat=ios)
    if (ok) ok = ios == 0
    do i = 1, n
      if (.not. ok) exit
      call next()
      sp1 = index(line, " ")
      call to_token(line(:sp1 - 1), r%steps(i)%token)
      if (ok) ok = len_trim(line) == sp1 + 82 .and. is_hex(line(sp1 + 1:sp1 + 64), 64) .and. &
                   line(sp1 + 65:sp1 + 65) == " " .and. line(sp1 + 74:sp1 + 74) == " "
      if (.not. ok) exit
      r%steps(i)%digest = line(sp1 + 1:sp1 + 64)
      call to_real(line(sp1 + 66:sp1 + 73), r%steps(i)%top1)
      call to_real(line(sp1 + 75:sp1 + 82), r%steps(i)%top2)
      r%n_steps = i
    end do
    call next()
    ok = ok .and. trim(line) == "end"
    if (ok) then
      read (u, '(a)', iostat=ios) line
      if (ios == 0) then
        line_no = line_no + 1
        ok = .false.
      end if
    end if
    close (u, iostat=ios)
    if (ok) then
      status = ft_status_ok()
    else
      write (line, '(a,i0)') "receipt is not valid at line ", line_no
      status = ft_status_err(FT_ERR_FORMAT, trim(line))
    end if
  contains
    subroutine next()
      integer :: k, m
      if (.not. ok) return
      line_no = line_no + 1
      line = ""
      read (u, '(a)', iostat=ios) line
      ok = ios == 0 .and. line(LINE_MAX:LINE_MAX) == " "
      m = len_trim(line)
      if (ok .and. m > 0) then
        if (iachar(line(m:m)) == 13) line(m:m) = " "
      end if
      do k = 1, len_trim(line)
        if (iachar(line(k:k)) < 32 .or. iachar(line(k:k)) > 126) ok = .false.
      end do
    end subroutine next

    subroutine get_text(key, value)
      character(len=*), intent(in) :: key
      character(len=:), allocatable, intent(out) :: value
      call next()
      value = ""
      if (.not. ok) return
      ok = index(line, key // " ") == 1 .and. len_trim(line) > len(key) + 1
      if (ok) value = trim(line(len(key) + 2:))
    end subroutine get_text

    subroutine get_flag(key, value)
      character(len=*), intent(in) :: key
      logical, intent(out) :: value
      call get_text(key, text)
      ok = ok .and. (text == "yes" .or. text == "no")
      value = text == "yes"
    end subroutine get_flag

    subroutine get_int(key, value)
      character(len=*), intent(in) :: key
      integer, intent(out) :: value
      value = 0
      call get_text(key, text)
      if (ok) call to_int(text, v, ok)
      if (ok) ok = abs(v) <= int(huge(value), int64)
      if (ok) value = int(v)
    end subroutine get_int

    subroutine get_real(key, value)
      character(len=*), intent(in) :: key
      real(real32), intent(out) :: value
      call get_text(key, text)
      call to_real(text, value)
    end subroutine get_real

    subroutine to_real(word, value)
      character(len=*), intent(in) :: word
      real(real32), intent(out) :: value
      integer(int64) :: bits
      value = 0.0_real32
      if (ok) ok = is_hex(word, 8)
      if (.not. ok) return
      read (word, '(z8)') bits
      if (bits > 2147483647_int64) bits = bits - 4294967296_int64
      value = transfer(int(bits, int32), value)
    end subroutine to_real

    subroutine to_token(word, id)
      character(len=*), intent(in) :: word
      integer(int32), intent(out) :: id
      integer(int64) :: wide
      id = 0_int32
      if (ok) call to_int(word, wide, ok)
      if (ok) ok = wide >= 0_int64 .and. wide <= int(huge(id), int64)
      if (ok) id = int(wide, int32)
    end subroutine to_token

    subroutine get_count(key, least_bytes, lowest, count)
      character(len=*), intent(in) :: key
      integer(int64), intent(in) :: least_bytes
      integer, intent(in) :: lowest
      integer, intent(out) :: count
      call get_int(key, count)
      if (ok) ok = count >= lowest .and. count <= TOKEN_LIMIT .and. int(count, int64) * least_bytes <= bytes
      if (.not. ok) count = 0
    end subroutine get_count
  end subroutine ft_receipt_read

  !> Strict decimal without list-directed shortcuts. Rejects values past 18 digits
  !> unless they still fit a signed 64-bit integer.
  pure subroutine to_int(word, value, ok)
    character(len=*), intent(in) :: word
    integer(int64), intent(out) :: value
    logical, intent(out) :: ok
    integer :: i, first
    integer(int64) :: digit

    value = 0_int64
    first = 1
    if (len(word) > 0) then
      if (word(1:1) == "-") first = 2
    end if
    ok = len(word) >= first .and. len(word) - first < 19
    if (ok) ok = verify(word(first:), "0123456789") == 0
    if (.not. ok) return
    ! Accumulate negatives so that the most negative seed survives.
    do i = first, len(word)
      digit = int(iachar(word(i:i)) - iachar("0"), int64)
      ok = value >= (-huge(value) - 1_int64 + digit) / 10_int64
      if (.not. ok) return
      value = 10_int64 * value - digit
    end do
    if (first == 1) then
      ok = value >= -huge(value)
      if (ok) value = -value
    end if
  end subroutine to_int

  pure logical function is_hex(word, width)
    character(len=*), intent(in) :: word
    integer, intent(in) :: width
    is_hex = len(word) == width .and. verify(word, "0123456789abcdefABCDEF") == 0
  end function is_hex

  pure function hex(x) result(text)
    real(real32), intent(in) :: x
    character(len=8) :: text
    write (text, '(z8.8)') transfer(x, 1_int32)
  end function hex

  pure function path_name(use_opt, use_par) result(name)
    logical, intent(in) :: use_opt, use_par
    character(len=3) :: name
    name = "ref"
    if (use_opt) name = "opt"
    if (use_par) name = "par"
  end function path_name

  pure function printable(text) result(clean)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: clean
    integer :: i
    clean = text(:min(len(text), LINE_MAX / 2))
    do i = 1, len(clean)
      if (iachar(clean(i:i)) < 32 .or. iachar(clean(i:i)) > 126) clean(i:i) = "?"
    end do
    clean = trim(clean)
    if (len(clean) == 0) clean = "unknown"
  end function printable

  !> Human-readable name for a run-receipt divergence kind.
  pure function ft_run_receipt_diverge_name(kind) result(name)
    integer, intent(in) :: kind
    character(len=:), allocatable :: name
    select case (kind)
    case (FT_RUN_DIVERGE_NONE)
      name = "none"
    case (FT_RUN_DIVERGE_MODEL)
      name = "model"
    case (FT_RUN_DIVERGE_TOOL)
      name = "tool"
    case (FT_RUN_DIVERGE_FILE)
      name = "file"
    case (FT_RUN_DIVERGE_BOARD)
      name = "board"
    case default
      name = "unknown"
    end select
  end function ft_run_receipt_diverge_name

  !> Inspect the first line of a receipt file to distinguish run receipts from single-turn receipts.
  subroutine ft_receipt_is_run_file(path, is_run, status)
    character(len=*), intent(in) :: path
    logical, intent(out) :: is_run
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, m
    character(len=LINE_MAX) :: line

    is_run = .false.
    open (newunit=u, file=path, status="old", action="read", form="formatted", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open receipt: " // trim(path))
      return
    end if
    line = ""
    read (u, '(a)', iostat=ios) line
    close (u, iostat=m)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_FORMAT, "receipt is empty or unreadable: " // trim(path))
      return
    end if
    m = len_trim(line)
    if (m > 0) then
      if (iachar(line(m:m)) == 13) line(m:m) = " "
    end if
    is_run = (trim(line) == RUN_MAGIC)
    status = ft_status_ok()
  end subroutine ft_receipt_is_run_file

  !> Initialize a multi-step agent or team run receipt.
  subroutine ft_run_receipt_init(rr, run_kind, model_sha256, seed, kv_type, &
                                 use_opt, use_par, deterministic, allow_files, status)
    type(ft_run_receipt_t), intent(out) :: rr
    integer, intent(in) :: run_kind
    character(len=*), intent(in) :: model_sha256
    integer(int64), intent(in) :: seed
    integer(int32), intent(in) :: kv_type
    logical, intent(in) :: use_opt, use_par, deterministic, allow_files
    type(ft_status_t), intent(out) :: status

    if ((run_kind /= FT_RUN_KIND_AGENT .and. run_kind /= FT_RUN_KIND_TEAM) .or. &
        .not. is_hex(model_sha256, 64) .or. kv_type < FT_KV_F32 .or. kv_type > FT_KV_Q8_0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "run receipt needs a valid kind, model digest and cache type")
      return
    end if
    rr%run_kind = run_kind
    rr%compiler = printable(ft_compiler_version_str())
    rr%options = ft_receipt_flags(ft_compiler_options_str())
    rr%model_sha256 = model_sha256
    rr%kv_type = kv_type
    rr%use_opt = use_opt
    rr%use_par = use_par
    rr%deterministic = deterministic
    rr%seed = seed
    rr%allow_files = allow_files
    rr%stop_reason = 0_int32
    rr%n_steps = 0
    rr%n_posts = 0
    allocate (rr%steps(0), rr%posts(0))
    status = ft_status_ok()
  end subroutine ft_run_receipt_init

  !> Append one recorded model/tool step to a run receipt.
  subroutine ft_run_receipt_add_step(rr, step_rec, status)
    type(ft_run_receipt_t), intent(inout) :: rr
    type(ft_run_step_receipt_t), intent(in) :: step_rec
    type(ft_status_t), intent(out) :: status
    type(ft_run_step_receipt_t), allocatable :: grown(:)
    integer :: i, rc

    if (rr%n_steps >= RUN_STEP_LIMIT) then
      status = ft_status_err(FT_ERR_LIMIT, "too many steps in run receipt")
      return
    end if
    if (step_rec%model_step%n_steps < 1 .or. .not. allocated(step_rec%model_step%prompt)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "run receipt step needs recorded model tokens")
      return
    end if
    allocate (grown(rr%n_steps + 1), stat=rc)
    if (rc /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for run receipt steps")
      return
    end if
    do i = 1, rr%n_steps
      grown(i) = rr%steps(i)
    end do
    grown(rr%n_steps + 1) = step_rec
    if (.not. allocated(grown(rr%n_steps + 1)%role)) grown(rr%n_steps + 1)%role = "agent"
    if (.not. allocated(grown(rr%n_steps + 1)%tool_name)) grown(rr%n_steps + 1)%tool_name = ""
    if (.not. allocated(grown(rr%n_steps + 1)%tool_args_json)) grown(rr%n_steps + 1)%tool_args_json = "{}"
    if (.not. allocated(grown(rr%n_steps + 1)%file_path)) grown(rr%n_steps + 1)%file_path = ""
    call move_alloc(grown, rr%steps)
    rr%n_steps = rr%n_steps + 1
    status = ft_status_ok()
  end subroutine ft_run_receipt_add_step

  !> Append one team blackboard post digest to a run receipt.
  subroutine ft_run_receipt_add_post(rr, post_rec, status)
    type(ft_run_receipt_t), intent(inout) :: rr
    type(ft_board_digest_t), intent(in) :: post_rec
    type(ft_status_t), intent(out) :: status
    type(ft_board_digest_t), allocatable :: grown(:)
    integer :: i, rc

    if (rr%n_posts >= RUN_POST_LIMIT) then
      status = ft_status_err(FT_ERR_LIMIT, "too many blackboard posts in run receipt")
      return
    end if
    if (.not. is_hex(post_rec%value_sha256, 64)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "board post digest must be 64 hex chars")
      return
    end if
    allocate (grown(rr%n_posts + 1), stat=rc)
    if (rc /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for run receipt posts")
      return
    end if
    do i = 1, rr%n_posts
      grown(i) = rr%posts(i)
    end do
    grown(rr%n_posts + 1) = post_rec
    if (.not. allocated(grown(rr%n_posts + 1)%author)) grown(rr%n_posts + 1)%author = "team"
    if (.not. allocated(grown(rr%n_posts + 1)%key)) grown(rr%n_posts + 1)%key = "post"
    call move_alloc(grown, rr%posts)
    rr%n_posts = rr%n_posts + 1
    status = ft_status_ok()
  end subroutine ft_run_receipt_add_post

  !> Single-line printable ASCII sanitizer for fields written into run receipts.
  pure function safe_single_line(text) result(clean)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: clean
    integer :: i, n, code
    n = min(len(text), LINE_MAX - 32)
    allocate (character(len=n) :: clean)
    do i = 1, n
      code = iachar(text(i:i))
      if (code < 32 .or. code > 126) then
        clean(i:i) = " "
      else
        clean(i:i) = text(i:i)
      end if
    end do
    clean = trim(clean)
    if (len(clean) == 0) clean = "{}"
  end function safe_single_line

  !> Single-word identifier sanitizer (no spaces or control characters).
  pure function safe_token_word(text, fallback) result(word)
    character(len=*), intent(in) :: text, fallback
    character(len=:), allocatable :: word
    integer :: i, n, code
    n = min(len_trim(text), 64)
    if (n <= 0) then
      word = fallback
      return
    end if
    allocate (character(len=n) :: word)
    do i = 1, n
      code = iachar(text(i:i))
      if (code <= 32 .or. code > 126) then
        word(i:i) = "_"
      else
        word(i:i) = text(i:i)
      end if
    end do
  end function safe_token_word

  !> Write a multi-step agent or team run receipt. Never replaces an existing file.
  subroutine ft_run_receipt_write(path, rr, status)
    character(len=*), intent(in) :: path
    type(ft_run_receipt_t), intent(in) :: rr
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, s, i, n_bias
    character(len=:), allocatable :: role_w, tname_w, args_line, fpath_line, auth_w, key_w

    if (.not. allocated(rr%steps) .or. .not. allocated(rr%compiler) .or. &
        .not. allocated(rr%options) .or. rr%n_steps < 1 .or. .not. is_hex(rr%model_sha256, 64)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "the run receipt has no recorded steps")
      return
    end if
    open (newunit=u, file=path, status="new", action="write", form="formatted", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot create run receipt, or it already exists: " // trim(path))
      return
    end if

    call put(RUN_MAGIC)
    call put("kind " // merge("team ", "agent", rr%run_kind == FT_RUN_KIND_TEAM))
    call put("compiler " // rr%compiler)
    call put("options " // rr%options)
    call put("model_sha256 " // rr%model_sha256)
    call put("kv " // trim(KV_NAMES(rr%kv_type)))
    call put("path " // path_name(rr%use_opt, rr%use_par))
    call put("deterministic " // merge("yes", "no ", rr%deterministic))
    if (ios == 0) write (u, '(a,i0)', iostat=ios) "seed ", rr%seed
    call put("allow_files " // merge("yes", "no ", rr%allow_files))
    call put_int("stop_reason", int(rr%stop_reason))
    call put_int("run_steps", rr%n_steps)

    do s = 1, rr%n_steps
      associate (st => rr%steps(s), r => rr%steps(s)%model_step, sp => rr%steps(s)%model_step%sampler)
        role_w = safe_token_word(st%role, "agent")
        if (ios == 0) write (u, '(a,1x,i0,1x,i0,1x,a,1x,i0)', iostat=ios) &
          "step", st%round, st%step_num, role_w, st%reused_prefix
        call put_real("temperature", sp%temperature)
        call put_int("top_k", sp%top_k)
        call put_real("top_p", sp%top_p)
        call put_real("min_p", sp%min_p)
        call put_real("repeat_penalty", sp%repeat_penalty)
        call put_real("presence_penalty", sp%presence_penalty)
        call put_real("frequency_penalty", sp%frequency_penalty)
        call put_int("repeat_last_n", sp%repeat_last_n)
        call put("gumbel " // merge("yes", "no ", sp%use_gumbel))
        call put_real("dry_multiplier", sp%dry_multiplier)
        call put_real("dry_base", sp%dry_base)
        call put_int("dry_allowed_length", sp%dry_allowed_length)
        call put_int("dry_penalty_last_n", sp%dry_penalty_last_n)
        call put_real("xtc_probability", sp%xtc_probability)
        call put_real("xtc_threshold", sp%xtc_threshold)
        call put_real("top_n_sigma", sp%top_n_sigma)
        call put_real("typical_p", sp%typical_p)
        call put_real("mirostat_tau", sp%mirostat_tau)
        call put_real("mirostat_eta", sp%mirostat_eta)
        n_bias = 0
        if (allocated(sp%bias_ids)) n_bias = size(sp%bias_ids)
        call put_int("bias", n_bias)
        do i = 1, n_bias
          if (ios == 0) write (u, '(i0,1x,a)', iostat=ios) sp%bias_ids(i), hex(sp%bias_vals(i))
        end do
        call put_int("prompt", size(r%prompt))
        do i = 1, size(r%prompt)
          if (ios == 0) write (u, '(i0)', iostat=ios) r%prompt(i)
        end do
        call put_int("steps", r%n_steps)
        do i = 1, r%n_steps
          if (ios == 0) write (u, '(i0,1x,a,1x,a,1x,a)', iostat=ios) &
            r%steps(i)%token, r%steps(i)%digest, hex(r%steps(i)%top1), hex(r%steps(i)%top2)
        end do
        if (st%has_tool) then
          tname_w = safe_token_word(st%tool_name, "tool")
          if (ios == 0) write (u, '(a,1x,a,1x,a,1x,a)', iostat=ios) &
            "tool", merge("ok ", "err", st%tool_ok), tname_w, st%tool_result_sha256
          args_line = safe_single_line(st%tool_args_json)
          call put("tool_args " // args_line)
        else
          call put("tool none")
        end if
        if (st%has_file) then
          fpath_line = safe_single_line(st%file_path)
          if (ios == 0) write (u, '(a,1x,a,1x,a)', iostat=ios) "file", st%file_sha256, fpath_line
        else
          call put("file none")
        end if
      end associate
    end do

    call put_int("board_posts", rr%n_posts)
    do i = 1, rr%n_posts
      auth_w = safe_token_word(rr%posts(i)%author, "team")
      key_w = safe_token_word(rr%posts(i)%key, "post")
      if (ios == 0) write (u, '(a,1x,i0,1x,i0,1x,a,1x,a,1x,a)', iostat=ios) &
        "post", rr%posts(i)%seq, rr%posts(i)%round, auth_w, key_w, rr%posts(i)%value_sha256
    end do
    call put("end")

    if (ios == 0) then
      close (u, iostat=ios)
    else
      close (u, iostat=i)
    end if
    if (ios == 0) then
      status = ft_status_ok()
    else
      status = ft_status_err(FT_ERR_IO, "could not finish writing the run receipt: " // trim(path))
    end if
  contains
    subroutine put(line)
      character(len=*), intent(in) :: line
      if (ios == 0) write (u, '(a)', iostat=ios) trim(line)
    end subroutine put
    subroutine put_int(key, v)
      character(len=*), intent(in) :: key
      integer, intent(in) :: v
      if (ios == 0) write (u, '(a,1x,i0)', iostat=ios) key, v
    end subroutine put_int
    subroutine put_real(key, v)
      character(len=*), intent(in) :: key
      real(real32), intent(in) :: v
      if (ios == 0) write (u, '(a,1x,a)', iostat=ios) key, hex(v)
    end subroutine put_real
  end subroutine ft_run_receipt_write

  !> Read an untrusted multi-step agent or team run receipt.
  subroutine ft_run_receipt_read(path, rr, status)
    character(len=*), intent(in) :: path
    type(ft_run_receipt_t), intent(out) :: rr
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, n, s, i, sp1, line_no, n_run, n_posts_in, stop_i
    integer(int64) :: bytes, v
    character(len=LINE_MAX) :: line
    character(len=:), allocatable :: text, w1, w2, w3, w4, w5, rest
    logical :: ok

    open (newunit=u, file=path, status="old", action="read", form="formatted", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open run receipt: " // trim(path))
      return
    end if
    line_no = 0
    ok = .true.
    bytes = -1_int64
    inquire (unit=u, size=bytes, iostat=ios)
    if (ios /= 0 .or. bytes < 1_int64 .or. bytes > MAX_FILE_BYTES) then
      close (u, iostat=ios)
      status = ft_status_err(FT_ERR_LIMIT, "run receipt is empty or larger than 128 MiB")
      return
    end if

    call next()
    ok = ok .and. trim(line) == RUN_MAGIC
    call get_text("kind", text)
    if (text == "agent") then
      rr%run_kind = FT_RUN_KIND_AGENT
    else if (text == "team") then
      rr%run_kind = FT_RUN_KIND_TEAM
    else
      ok = .false.
    end if
    call get_text("compiler", rr%compiler)
    call get_text("options", rr%options)
    call get_text("model_sha256", text)
    ok = ok .and. is_hex(text, 64)
    if (ok) rr%model_sha256 = text
    call get_text("kv", text)
    n = -1
    do i = 0, 2
      if (text == trim(KV_NAMES(i))) n = i
    end do
    ok = ok .and. n >= 0
    if (ok) rr%kv_type = int(n, int32)
    call get_text("path", text)
    ok = ok .and. (text == "ref" .or. text == "opt" .or. text == "par")
    rr%use_opt = text == "opt"
    rr%use_par = text == "par"
    call get_flag("deterministic", rr%deterministic)
    call get_text("seed", text)
    if (ok) call to_int(text, rr%seed, ok)
    call get_flag("allow_files", rr%allow_files)
    call get_int("stop_reason", stop_i)
    if (ok) ok = stop_i >= 0 .and. stop_i <= 32
    if (ok) rr%stop_reason = int(stop_i, int32)

    call get_int("run_steps", n_run)
    if (ok) ok = n_run >= 1 .and. n_run <= RUN_STEP_LIMIT .and. int(n_run, int64) * 100_int64 <= bytes
    if (ok) then
      allocate (rr%steps(n_run), stat=ios)
      ok = ios == 0
    end if
    rr%n_steps = 0

    do s = 1, n_run
      if (.not. ok) exit
      call get_text("step", text)
      call split_word(text, w1, rest)
      call split_word(rest, w2, text)
      call split_word(text, w3, rest)
      call split_word(rest, w4, text)
      if (ok) ok = len(w1) > 0 .and. len(w2) > 0 .and. len(w3) > 0 .and. len(w4) > 0 .and. len(text) == 0
      if (ok) then
        call parse_nonneg_int(w1, rr%steps(s)%round)
        call parse_nonneg_int(w2, rr%steps(s)%step_num)
        rr%steps(s)%role = w3
        call parse_nonneg_int(w4, rr%steps(s)%reused_prefix)
      end if

      associate (r => rr%steps(s)%model_step)
        r%compiler = rr%compiler
        r%options = rr%options
        r%model_sha256 = rr%model_sha256
        r%kv_type = rr%kv_type
        r%use_opt = rr%use_opt
        r%use_par = rr%use_par
        r%deterministic = rr%deterministic
        r%seed = rr%seed

        call get_real("temperature", r%sampler%temperature)
        call get_int("top_k", r%sampler%top_k)
        call get_real("top_p", r%sampler%top_p)
        call get_real("min_p", r%sampler%min_p)
        call get_real("repeat_penalty", r%sampler%repeat_penalty)
        call get_real("presence_penalty", r%sampler%presence_penalty)
        call get_real("frequency_penalty", r%sampler%frequency_penalty)
        call get_int("repeat_last_n", r%sampler%repeat_last_n)
        call get_flag("gumbel", r%sampler%use_gumbel)
        call get_real("dry_multiplier", r%sampler%dry_multiplier)
        call get_real("dry_base", r%sampler%dry_base)
        call get_int("dry_allowed_length", r%sampler%dry_allowed_length)
        call get_int("dry_penalty_last_n", r%sampler%dry_penalty_last_n)
        call get_real("xtc_probability", r%sampler%xtc_probability)
        call get_real("xtc_threshold", r%sampler%xtc_threshold)
        call get_real("top_n_sigma", r%sampler%top_n_sigma)
        call get_real("typical_p", r%sampler%typical_p)
        call get_real("mirostat_tau", r%sampler%mirostat_tau)
        call get_real("mirostat_eta", r%sampler%mirostat_eta)

        call get_count("bias", 11_int64, 0, n)
        if (ok) allocate (r%sampler%bias_ids(n), r%sampler%bias_vals(n), stat=ios)
        if (ok) ok = ios == 0
        do i = 1, n
          if (.not. ok) exit
          call next()
          sp1 = index(line, " ")
          if (sp1 <= 1) then
            ok = .false.
            exit
          end if
          call to_token(line(:sp1 - 1), r%sampler%bias_ids(i))
          call to_real(trim(line(sp1 + 1:)), r%sampler%bias_vals(i))
        end do
        call get_count("prompt", 2_int64, 1, n)
        if (ok) allocate (r%prompt(n), stat=ios)
        if (ok) ok = ios == 0
        do i = 1, n
          if (.not. ok) exit
          call next()
          call to_token(trim(line), r%prompt(i))
        end do
        call get_count("steps", 85_int64, 1, n)
        if (ok) allocate (r%steps(n), stat=ios)
        if (ok) ok = ios == 0
        do i = 1, n
          if (.not. ok) exit
          call next()
          sp1 = index(line, " ")
          if (sp1 <= 1) then
            ok = .false.
            exit
          end if
          call to_token(line(:sp1 - 1), r%steps(i)%token)
          if (ok) ok = len_trim(line) == sp1 + 82 .and. is_hex(line(sp1 + 1:sp1 + 64), 64) .and. &
                       line(sp1 + 65:sp1 + 65) == " " .and. line(sp1 + 74:sp1 + 74) == " "
          if (.not. ok) exit
          r%steps(i)%digest = line(sp1 + 1:sp1 + 64)
          call to_real(line(sp1 + 66:sp1 + 73), r%steps(i)%top1)
          call to_real(line(sp1 + 75:sp1 + 82), r%steps(i)%top2)
          r%n_steps = i
        end do
      end associate

      call get_text("tool", text)
      if (ok) then
        if (text == "none") then
          rr%steps(s)%has_tool = .false.
          rr%steps(s)%tool_ok = .false.
          rr%steps(s)%tool_name = ""
          rr%steps(s)%tool_args_json = "{}"
          rr%steps(s)%tool_result_sha256 = ""
        else
          call split_word(text, w1, rest)
          call split_word(rest, w2, text)
          call split_word(text, w3, rest)
          ok = (w1 == "ok" .or. w1 == "err") .and. len(w2) > 0 .and. is_hex(w3, 64) .and. len(rest) == 0
          if (ok) then
            rr%steps(s)%has_tool = .true.
            rr%steps(s)%tool_ok = (w1 == "ok")
            rr%steps(s)%tool_name = w2
            rr%steps(s)%tool_result_sha256 = w3
            call get_text("tool_args", rr%steps(s)%tool_args_json)
          end if
        end if
      end if

      call get_text("file", text)
      if (ok) then
        if (text == "none") then
          rr%steps(s)%has_file = .false.
          rr%steps(s)%file_path = ""
          rr%steps(s)%file_sha256 = ""
        else
          call split_word(text, w1, rest)
          ok = is_hex(w1, 64) .and. len_trim(rest) > 0
          if (ok) then
            rr%steps(s)%has_file = .true.
            rr%steps(s)%file_sha256 = w1
            rr%steps(s)%file_path = trim(rest)
          end if
        end if
      end if

      if (ok) rr%n_steps = s
    end do

    call get_int("board_posts", n_posts_in)
    if (ok) ok = n_posts_in >= 0 .and. n_posts_in <= RUN_POST_LIMIT .and. &
                 int(n_posts_in, int64) * 70_int64 <= bytes
    if (ok) then
      allocate (rr%posts(n_posts_in), stat=ios)
      ok = ios == 0
    end if
    rr%n_posts = 0
    do i = 1, n_posts_in
      if (.not. ok) exit
      call get_text("post", text)
      call split_word(text, w1, rest)
      call split_word(rest, w2, text)
      call split_word(text, w3, rest)
      call split_word(rest, w4, text)
      call split_word(text, w5, rest)
      if (ok) ok = len(w1) > 0 .and. len(w2) > 0 .and. len(w3) > 0 .and. len(w4) > 0 .and. &
                   is_hex(w5, 64) .and. len(rest) == 0
      if (ok) then
        call parse_nonneg_int(w1, rr%posts(i)%seq)
        call parse_nonneg_int(w2, rr%posts(i)%round)
        rr%posts(i)%author = w3
        rr%posts(i)%key = w4
        rr%posts(i)%value_sha256 = w5
        rr%n_posts = i
      end if
    end do

    call next()
    ok = ok .and. trim(line) == "end"
    if (ok) then
      read (u, '(a)', iostat=ios) line
      if (ios == 0) then
        line_no = line_no + 1
        ok = .false.
      end if
    end if
    close (u, iostat=ios)
    if (ok) then
      status = ft_status_ok()
    else
      write (line, '(a,i0)') "run receipt is not valid at line ", line_no
      status = ft_status_err(FT_ERR_FORMAT, trim(line))
    end if
  contains
    subroutine next()
      integer :: k, m
      if (.not. ok) return
      line_no = line_no + 1
      line = ""
      read (u, '(a)', iostat=ios) line
      ok = ios == 0 .and. line(LINE_MAX:LINE_MAX) == " "
      m = len_trim(line)
      if (ok .and. m > 0) then
        if (iachar(line(m:m)) == 13) line(m:m) = " "
      end if
      do k = 1, len_trim(line)
        if (iachar(line(k:k)) < 32 .or. iachar(line(k:k)) > 126) ok = .false.
      end do
    end subroutine next

    subroutine get_text(key, value)
      character(len=*), intent(in) :: key
      character(len=:), allocatable, intent(out) :: value
      call next()
      value = ""
      if (.not. ok) return
      ok = index(line, key // " ") == 1 .and. len_trim(line) > len(key) + 1
      if (ok) value = trim(line(len(key) + 2:))
    end subroutine get_text

    subroutine get_flag(key, value)
      character(len=*), intent(in) :: key
      logical, intent(out) :: value
      call get_text(key, text)
      ok = ok .and. (text == "yes" .or. text == "no")
      value = text == "yes"
    end subroutine get_flag

    subroutine get_int(key, value)
      character(len=*), intent(in) :: key
      integer, intent(out) :: value
      value = 0
      call get_text(key, text)
      if (ok) call to_int(text, v, ok)
      if (ok) ok = abs(v) <= int(huge(value), int64)
      if (ok) value = int(v)
    end subroutine get_int

    subroutine parse_nonneg_int(word, value)
      character(len=*), intent(in) :: word
      integer, intent(out) :: value
      integer(int64) :: wv
      value = 0
      if (ok) call to_int(word, wv, ok)
      if (ok) ok = wv >= 0_int64 .and. wv <= int(huge(value), int64)
      if (ok) value = int(wv)
    end subroutine parse_nonneg_int

    subroutine get_real(key, value)
      character(len=*), intent(in) :: key
      real(real32), intent(out) :: value
      call get_text(key, text)
      call to_real(text, value)
    end subroutine get_real

    subroutine to_real(word, value)
      character(len=*), intent(in) :: word
      real(real32), intent(out) :: value
      integer(int64) :: bits
      value = 0.0_real32
      if (ok) ok = is_hex(word, 8)
      if (.not. ok) return
      read (word, '(z8)') bits
      if (bits > 2147483647_int64) bits = bits - 4294967296_int64
      value = transfer(int(bits, int32), value)
    end subroutine to_real

    subroutine to_token(word, id)
      character(len=*), intent(in) :: word
      integer(int32), intent(out) :: id
      integer(int64) :: wide
      id = 0_int32
      if (ok) call to_int(word, wide, ok)
      if (ok) ok = wide >= 0_int64 .and. wide <= int(huge(id), int64)
      if (ok) id = int(wide, int32)
    end subroutine to_token

    subroutine get_count(key, least_bytes, lowest, count)
      character(len=*), intent(in) :: key
      integer(int64), intent(in) :: least_bytes
      integer, intent(in) :: lowest
      integer, intent(out) :: count
      call get_int(key, count)
      if (ok) ok = count >= lowest .and. count <= TOKEN_LIMIT .and. int(count, int64) * least_bytes <= bytes
      if (.not. ok) count = 0
    end subroutine get_count

    subroutine split_word(src, head, tail)
      character(len=*), intent(in) :: src
      character(len=:), allocatable, intent(out) :: head, tail
      integer :: p, n_src, q
      n_src = len_trim(src)
      p = 1
      do while (p <= n_src)
        if (src(p:p) /= " ") exit
        p = p + 1
      end do
      if (p > n_src) then
        head = ""
        tail = ""
        return
      end if
      q = p
      do while (q <= n_src)
        if (src(q:q) == " ") exit
        q = q + 1
      end do
      head = src(p:q - 1)
      do while (q <= n_src)
        if (src(q:q) /= " ") exit
        q = q + 1
      end do
      if (q <= n_src) then
        tail = src(q:n_src)
      else
        tail = ""
      end if
    end subroutine split_word
  end subroutine ft_run_receipt_read

end module ft_receipt
