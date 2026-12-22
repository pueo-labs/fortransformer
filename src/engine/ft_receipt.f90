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

  integer, parameter :: FT_RECEIPT_SAME_BITS = 0   !! every logit digest matches
  integer, parameter :: FT_RECEIPT_SAME_TOKENS = 1 !! logits differ, tokens match
  integer, parameter :: FT_RECEIPT_DIFFERENT = 2   !! tokens differ

  integer, parameter :: LINE_MAX = 2048
  integer, parameter :: TOKEN_LIMIT = 1048576
  integer(int64), parameter :: MAX_FILE_BYTES = 134217728_int64
  character(len=*), parameter :: MAGIC = "fortransformer receipt 1"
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

end module ft_receipt
