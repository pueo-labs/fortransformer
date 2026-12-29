!> Wave 5 Byte-level BPE primitives (Kernel K16):
!>   - Exact GPT-2 byte <-> Unicode printable code point table (unicode.cpp:155-172)
!>   - Hand-written zero-regex pre-tokenizer scanners (gpt2 and smollm/llama-bpe)
!>   - Hand-written FNV-1a open-addressing merge-rank hash table
!>
!> 100% standard Fortran 2018, zero external dependencies.
module ft_bpe
  use ft_kinds, only: int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, FT_ERR_LIMIT
  use ft_unicode, only: ft_is_letter, ft_is_mark, ft_is_number, ft_is_punctuation, ft_is_space
  use ft_utf8, only: ft_utf8_decode_strict
  implicit none
  private

  public :: ft_bpe_merges_t
  public :: ft_bpe_byte_to_cp, ft_bpe_cp_to_byte, ft_bpe_encode_bytes, ft_bpe_decode_utf8
  public :: ft_bpe_pretokenize, ft_bpe_split_rule, ft_bpe_adds_bos, ft_bpe_whole_words

  integer, parameter, public :: FT_SPLIT_UNKNOWN = 0
  integer, parameter, public :: FT_SPLIT_GPT2 = 1     ! letters, digits and others in runs
  integer, parameter, public :: FT_SPLIT_DIGIT = 2    ! the same, one digit at a time
  integer, parameter, public :: FT_SPLIT_LLAMA3 = 3   ! up to three digits, newline runs
  integer, parameter, public :: FT_SPLIT_QWEN2 = 4    ! as Llama 3, one digit at a time
  integer, parameter, public :: FT_SPLIT_MINICPM5 = 5 ! as Llama 3, digits cut out first
  integer, parameter, public :: FT_SPLIT_QWEN35 = 6   ! as Qwen 2, words keep combining marks
  integer, parameter, public :: FT_SPLIT_DEFAULT = 7  ! punctuation cut out, then GPT-2, then digits
  public :: ft_bpe_merges_build, ft_bpe_merges_rank, ft_bpe_merges_free

  integer(int64), parameter :: FNV_OFFSET_BASIS = 2166136261_int64
  integer(int64), parameter :: FNV_PRIME        = 16777619_int64
  integer(int64), parameter :: MASK32           = 4294967295_int64

  type :: ft_bpe_merges_t
    integer(int32) :: count = 0_int32
    character(len=:), allocatable :: pool
    integer(int64), allocatable :: offsets(:)
    integer(int64) :: ht_cap = 0_int64
    integer(int32), allocatable :: ht_slot(:)
  end type ft_bpe_merges_t

contains

  pure integer(int64) function fnv1a_str(text) result(h)
    character(len=*), intent(in) :: text
    integer :: i
    integer(int64) :: b

    h = FNV_OFFSET_BASIS
    do i = 1, len(text)
      b = int(iand(iachar(text(i:i)), 255), int64)
      h = ieor(h, b)
      h = iand(h * FNV_PRIME, MASK32)
    end do
  end function fnv1a_str

  !> Exact GPT-2 byte-to-Unicode code point map (llama.cpp src/unicode.cpp:155-172):
  !> Printable ranges 0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF map to themselves;
  !> remaining 68 bytes map in order to U+0100..U+0143 (256..323).
  pure integer(int32) function ft_bpe_byte_to_cp(b) result(cp)
    integer(int32), intent(in) :: b
    integer(int32) :: ub

    ub = iand(b, 255_int32)
    if ((ub >= 33_int32 .and. ub <= 126_int32) .or. &
        (ub >= 161_int32 .and. ub <= 172_int32) .or. &
        (ub >= 174_int32 .and. ub <= 255_int32)) then
      cp = ub
    else if (ub <= 32_int32) then
      cp = 256_int32 + ub
    else if (ub <= 160_int32) then
      ! 33 bytes (0..32) already assigned; 0x7F..0xA0 (127..160) follow at 289..322
      cp = 256_int32 + 33_int32 + (ub - 127_int32)
    else
      ! 0xAD (173) is the 68th non-printable byte -> U+0143 (323)
      cp = 323_int32
    end if
  end function ft_bpe_byte_to_cp

  !> Inverse GPT-2 code point -> byte [0..255], or -1 if cp is not in the 256-entry table.
  pure integer(int32) function ft_bpe_cp_to_byte(cp) result(b)
    integer(int32), intent(in) :: cp

    if ((cp >= 33_int32 .and. cp <= 126_int32) .or. &
        (cp >= 161_int32 .and. cp <= 172_int32) .or. &
        (cp >= 174_int32 .and. cp <= 255_int32)) then
      b = cp
    else if (cp >= 256_int32 .and. cp <= 288_int32) then
      b = cp - 256_int32
    else if (cp >= 289_int32 .and. cp <= 322_int32) then
      b = 127_int32 + (cp - 289_int32)
    else if (cp == 323_int32) then
      b = 173_int32
    else
      b = -1_int32
    end if
  end function ft_bpe_cp_to_byte

  !> Encode a raw byte string into GPT-2 byte-level BPE UTF-8 representation.
  pure function ft_bpe_encode_bytes(raw) result(out)
    character(len=*), intent(in) :: raw
    character(len=:), allocatable :: out
    integer :: i, n, out_len, pos
    integer(int32) :: ub, cp, b1, b2

    n = len(raw)
    out_len = 0
    do i = 1, n
      ub = iand(iachar(raw(i:i)), 255_int32)
      cp = ft_bpe_byte_to_cp(ub)
      if (cp < 128_int32) then
        out_len = out_len + 1
      else
        out_len = out_len + 2
      end if
    end do

    allocate (character(len=out_len) :: out)
    pos = 0
    do i = 1, n
      ub = iand(iachar(raw(i:i)), 255_int32)
      cp = ft_bpe_byte_to_cp(ub)
      if (cp < 128_int32) then
        pos = pos + 1
        out(pos:pos) = char(cp)
      else
        b1 = ior(192_int32, ishft(cp, -6))
        b2 = ior(128_int32, iand(cp, 63_int32))
        pos = pos + 1
        out(pos:pos) = char(b1)
        pos = pos + 1
        out(pos:pos) = char(b2)
      end if
    end do
  end function ft_bpe_encode_bytes

  !> Decode a GPT-2 byte-level BPE UTF-8 token string back to raw bytes.
  pure function ft_bpe_decode_utf8(bpe_str) result(out)
    character(len=*), intent(in) :: bpe_str
    character(len=:), allocatable :: out
    integer :: n, pos, out_len, k
    integer(int32) :: cp, step, bv
    logical :: valid

    n = len(bpe_str)
    out_len = 0
    pos = 1
    do while (pos <= n)
      call ft_utf8_decode_strict(bpe_str, pos, cp, step, valid)
      if (valid) then
        bv = ft_bpe_cp_to_byte(cp)
        if (bv >= 0_int32) then
          out_len = out_len + 1
        else
          out_len = out_len + int(step)
        end if
        pos = pos + int(step)
      else
        out_len = out_len + 1
        pos = pos + 1
      end if
    end do

    allocate (character(len=out_len) :: out)
    k = 0
    pos = 1
    do while (pos <= n)
      call ft_utf8_decode_strict(bpe_str, pos, cp, step, valid)
      if (valid) then
        bv = ft_bpe_cp_to_byte(cp)
        if (bv >= 0_int32) then
          k = k + 1
          out(k:k) = char(bv)
        else
          out(k + 1:k + int(step)) = bpe_str(pos:pos + int(step) - 1)
          k = k + int(step)
        end if
        pos = pos + int(step)
      else
        k = k + 1
        out(k:k) = bpe_str(pos:pos)
        pos = pos + 1
      end if
    end do
  end function ft_bpe_decode_utf8

  pure logical function is_other_nonspace(cp)
    integer(int32), intent(in) :: cp

    is_other_nonspace = (.not. ft_is_space(cp)) .and. &
                        (.not. ft_is_letter(cp)) .and. &
                        (.not. ft_is_number(cp))
  end function is_other_nonspace

  pure logical function is_newline(cp)
    integer(int32), intent(in) :: cp

    is_newline = (cp == 10_int32 .or. cp == 13_int32)
  end function is_newline

  !> Check GPT-2 English contraction at 1-based code-point index idx:
  !>   's | 't | 're | 've | 'm | 'll | 'd   (case-insensitive when ci is true)
  pure integer function match_contraction(cps, n_cp, idx, ci) result(clen)
    integer(int32), intent(in) :: cps(:)
    integer, intent(in) :: n_cp, idx
    logical, intent(in) :: ci
    integer(int32) :: c1, c2

    clen = 0
    if (idx + 1 > n_cp) return
    if (cps(idx) /= 39_int32) return ! "'"

    c1 = to_ascii_lower(cps(idx + 1), ci)
    if (c1 == iachar('s') .or. c1 == iachar('t') .or. &
        c1 == iachar('m') .or. c1 == iachar('d')) then
      clen = 2
      return
    end if
    if (idx + 2 <= n_cp) then
      c2 = to_ascii_lower(cps(idx + 2), ci)
      if ((c1 == iachar('r') .and. c2 == iachar('e')) .or. &
          (c1 == iachar('v') .and. c2 == iachar('e')) .or. &
          (c1 == iachar('l') .and. c2 == iachar('l'))) then
        clen = 3
        return
      end if
    end if
  end function match_contraction

  pure integer(int32) function to_ascii_lower(cp, enable) result(out)
    integer(int32), intent(in) :: cp
    logical, intent(in) :: enable

    if (enable .and. cp >= 65_int32 .and. cp <= 90_int32) then
      out = cp + 32_int32
    else
      out = cp
    end if
  end function to_ascii_lower

  !> The split rule for a tokenizer.ggml.pre name, as in llama-vocab.cpp. Only
  !> names whose rule is exactly one of these appear.
  pure integer function ft_bpe_split_rule(pre_name) result(rule)
    character(len=*), intent(in) :: pre_name

    select case (pre_name)
    case ("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", &
          "lfm2", "dbrx", "smaug-bpe")
      rule = FT_SPLIT_LLAMA3
    case ("qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "megrez", "stablelm2", &
          "hunyuan", "solar-open", "grok-2")
      rule = FT_SPLIT_QWEN2
    case ("qwen35", "qwen35moe")
      rule = FT_SPLIT_QWEN35
    case ("minicpm5")
      rule = FT_SPLIT_MINICPM5
    case ("smollm", "starcoder", "refact", "command-r", "codeshell", "exaone", "minerva-7b", "mellum2")
      rule = FT_SPLIT_DIGIT
    case ("default")
      rule = FT_SPLIT_DEFAULT
    case ("gpt2", "gpt-2", "phi-2", "gigachat", "a.x-4.0", "mellum", "exaone4", "mpt", &
          "olmo", "jais", "trillion", "granite-docling")
      rule = FT_SPLIT_GPT2
    case default
      rule = FT_SPLIT_UNKNOWN
    end select
  end function ft_bpe_split_rule

  !> True when a prompt starts with the begin token unless the file says no.
  pure logical function ft_bpe_adds_bos(pre_name) result(adds)
    character(len=*), intent(in) :: pre_name

    select case (pre_name)
    case ("llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano", "lfm2")
      adds = .true.
    case default
      adds = .false.
    end select
  end function ft_bpe_adds_bos

  !> True when a word that is itself a token is used whole, before any merge.
  pure logical function ft_bpe_whole_words(pre_name) result(whole)
    character(len=*), intent(in) :: pre_name

    whole = ft_bpe_adds_bos(pre_name) .or. pre_name == "minicpm5"
  end function ft_bpe_whole_words

  !> Hand-written zero-regex BPE pre-tokenizer scanner (docs/math/04-decoding.md).
  !> Splits text into byte ranges (starts(k), lens(k)) for k = 1..n_chunks.
  !> pre_name picks one of the rules in ft_bpe_split_rule. A file with any other
  !> name is refused when its tokenizer loads.
  recursive subroutine ft_bpe_pretokenize(text, pre_name, starts, lens, n_chunks)
    character(len=*), intent(in) :: text, pre_name
    integer, allocatable, intent(out) :: starts(:), lens(:)
    integer, intent(out) :: n_chunks
    integer :: n_bytes, n_cp, pos, idx, end_idx, clen, b_start, b_end, last_nl, k, max_dig, rule
    integer(int32) :: cp, next_cp, step
    logical :: valid, is_qwen_llama, is_smollm, ci_contraction, has_next, with_marks
    integer(int32), allocatable :: cps(:)
    integer, allocatable :: cp_off(:), cp_len(:)

    n_bytes = len(text)
    n_chunks = 0
    if (n_bytes == 0) then
      allocate (starts(0), lens(0))
      return
    end if

    rule = ft_bpe_split_rule(pre_name)
    if (rule == FT_SPLIT_DEFAULT) then
      call split_default(text, starts, lens, n_chunks)
      return
    end if
    is_qwen_llama = (rule == FT_SPLIT_LLAMA3 .or. rule == FT_SPLIT_QWEN2 .or. rule == FT_SPLIT_MINICPM5 .or. &
                     rule == FT_SPLIT_QWEN35)
    with_marks = (rule == FT_SPLIT_QWEN35)
    is_smollm = (rule == FT_SPLIT_DIGIT)
    ci_contraction = is_qwen_llama

    ! Decode text into parallel code-point & byte-offset arrays
    allocate (cps(n_bytes), cp_off(n_bytes), cp_len(n_bytes))
    n_cp = 0
    pos = 1
    do while (pos <= n_bytes)
      call ft_utf8_decode_strict(text, pos, cp, step, valid)
      n_cp = n_cp + 1
      cp_off(n_cp) = pos
      if (valid) then
        cps(n_cp) = cp
        cp_len(n_cp) = int(step)
        pos = pos + int(step)
      else
        ! Invalid byte treated as non-letter/non-number/non-space raw byte
        cps(n_cp) = -iand(iachar(text(pos:pos)), 255_int32)
        cp_len(n_cp) = 1
        pos = pos + 1
      end if
    end do

    allocate (starts(n_cp), lens(n_cp))
    idx = 1
    do while (idx <= n_cp)
      has_next = (idx + 1 <= n_cp)
      next_cp = 0_int32
      if (has_next) next_cp = cps(idx + 1)
      if (is_qwen_llama) then
        ! Qwen2 / Llama-3 regex (llama-vocab.cpp):
        ! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        clen = match_contraction(cps, n_cp, idx, ci_contraction)
        if (clen > 0) then
          end_idx = idx + clen - 1
        else if ((.not. is_newline(cps(idx))) .and. &
                 (.not. in_word(cps(idx))) .and. &
                 (.not. ft_is_number(cps(idx))) .and. &
                 has_next .and. in_word(next_cp)) then
          end_idx = idx + 1
          do while (end_idx + 1 <= n_cp)
            if (.not. in_word(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (in_word(cps(idx))) then
          end_idx = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. in_word(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (ft_is_number(cps(idx))) then
          max_dig = 3
          if (rule == FT_SPLIT_QWEN2 .or. rule == FT_SPLIT_QWEN35) max_dig = 1
          end_idx = idx
          do while (end_idx + 1 <= n_cp .and. (end_idx - idx + 1) < max_dig)
            if (.not. ft_is_number(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if ((cps(idx) == 32_int32 .and. has_next .and. &
                  is_symbol(next_cp)) .or. &
                 is_symbol(cps(idx))) then
          if (cps(idx) == 32_int32) then
            end_idx = idx + 1
          else
            end_idx = idx
          end if
          do while (end_idx + 1 <= n_cp)
            if (.not. is_symbol(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
          do while (end_idx + 1 <= n_cp)
            if (.not. is_newline(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (ft_is_space(cps(idx))) then
          end_idx = idx
          last_nl = 0
          if (is_newline(cps(idx))) last_nl = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_space(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
            if (is_newline(cps(end_idx))) last_nl = end_idx
          end do
          if (last_nl > 0) then
            end_idx = last_nl
          else if (end_idx > idx .and. end_idx < n_cp) then
            ! MiniCPM5 cuts digits out first, so spaces before one stay together.
            if (.not. (rule == FT_SPLIT_MINICPM5 .and. ft_is_number(cps(end_idx + 1)))) end_idx = end_idx - 1
          end if
        else
          end_idx = idx
        end if
      else
        ! SmolLM (\p{N} split + GPT-2) and GPT-2 / default:
        ! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
        clen = match_contraction(cps, n_cp, idx, .false.)
        if (is_smollm .and. ft_is_number(cps(idx))) then
          end_idx = idx
        else if (clen > 0) then
          end_idx = idx + clen - 1
        else if (cps(idx) == 32_int32 .and. has_next .and. &
                 ft_is_letter(next_cp)) then
          end_idx = idx + 1
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_letter(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (ft_is_letter(cps(idx))) then
          end_idx = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_letter(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if ((.not. is_smollm) .and. cps(idx) == 32_int32 .and. &
                 has_next .and. ft_is_number(next_cp)) then
          end_idx = idx + 1
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_number(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if ((.not. is_smollm) .and. ft_is_number(cps(idx))) then
          end_idx = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_number(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (cps(idx) == 32_int32 .and. has_next .and. &
                 is_other_nonspace(next_cp)) then
          end_idx = idx + 1
          do while (end_idx + 1 <= n_cp)
            if (.not. is_other_nonspace(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (is_other_nonspace(cps(idx))) then
          end_idx = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. is_other_nonspace(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
        else if (ft_is_space(cps(idx))) then
          end_idx = idx
          do while (end_idx + 1 <= n_cp)
            if (.not. ft_is_space(cps(end_idx + 1))) exit
            end_idx = end_idx + 1
          end do
          if (end_idx > idx .and. end_idx < n_cp) then
            if (.not. (is_smollm .and. ft_is_number(cps(end_idx + 1)))) then
              end_idx = end_idx - 1
            end if
          end if
        else
          end_idx = idx
        end if
      end if

      k = end_idx
      b_start = cp_off(idx)
      b_end = cp_off(k) + cp_len(k) - 1
      n_chunks = n_chunks + 1
      starts(n_chunks) = b_start
      lens(n_chunks) = b_end - b_start + 1
      idx = end_idx + 1
    end do

    deallocate (cps, cp_off, cp_len)

  contains

    pure logical function in_word(cp)
      integer(int32), intent(in) :: cp

      in_word = ft_is_letter(cp)
      if (with_marks .and. .not. in_word) in_word = ft_is_mark(cp)
    end function in_word

    pure logical function is_symbol(cp)
      integer(int32), intent(in) :: cp

      is_symbol = is_other_nonspace(cp)
      if (with_marks .and. is_symbol) is_symbol = .not. ft_is_mark(cp)
    end function is_symbol
  end subroutine ft_bpe_pretokenize

  !> The rule llama.cpp uses for a file that names no rule. Four passes, each on
  !> the pieces of the one before: runs of punctuation and the signs $+<=>^~|,
  !> the GPT-2 rule, runs of numbers, and three ASCII digits at a time.
  recursive subroutine split_default(text, starts, lens, n_chunks)
    character(len=*), intent(in) :: text
    integer, allocatable, intent(out) :: starts(:), lens(:)
    integer, intent(out) :: n_chunks
    integer, allocatable :: first(:), length(:)
    integer :: at, next, k, m
    logical :: signs

    allocate (starts(len(text)), lens(len(text)))
    n_chunks = 0
    at = 1
    do while (at <= len(text))
      signs = is_sign(code_point(text, at))
      next = at
      do while (next <= len(text))
        if (is_sign(code_point(text, next)) .neqv. signs) exit
        next = next + width(text, next)
      end do
      if (signs) then
        call add(at, next - 1)
      else
        call ft_bpe_pretokenize(text(at:next - 1), "gpt2", first, length, m)
        do k = 1, m
          call split_numbers(at + first(k) - 1, at + first(k) + length(k) - 2)
        end do
      end if
      at = next
    end do

  contains

    subroutine add(first_byte, last_byte)
      integer, intent(in) :: first_byte, last_byte

      if (last_byte < first_byte) return
      n_chunks = n_chunks + 1
      starts(n_chunks) = first_byte
      lens(n_chunks) = last_byte - first_byte + 1
    end subroutine add

    !> Cut the bytes low to high where a run of numbers begins or ends, and cut
    !> three ASCII digits at a time out of each run.
    subroutine split_numbers(low, high)
      integer, intent(in) :: low, high
      integer :: from, pos
      logical :: number, before

      from = low
      pos = low
      before = .false.
      do while (pos <= high)
        number = ft_is_number(code_point(text, pos))
        if (number .neqv. before) then
          call add(from, pos - 1)
          from = pos
        end if
        before = number
        if (pos + 2 <= high) then
          if (verify(text(pos:pos + 2), "0123456789") == 0) then
            call add(from, pos - 1)
            call add(pos, pos + 2)
            pos = pos + 3
            from = pos
            cycle
          end if
        end if
        pos = pos + width(text, pos)
      end do
      call add(from, high)
    end subroutine split_numbers
  end subroutine split_default

  pure logical function is_sign(cp)
    integer(int32), intent(in) :: cp

    is_sign = ft_is_punctuation(cp)
    if (cp > 0_int32 .and. cp < 128_int32) is_sign = is_sign .or. index("$+<=>^~|", achar(cp)) > 0
  end function is_sign

  !> The code point at byte pos, or a negative value for a byte that is not
  !> valid UTF-8.
  pure integer(int32) function code_point(text, pos) result(cp)
    character(len=*), intent(in) :: text
    integer, intent(in) :: pos
    integer(int32) :: step
    logical :: valid

    call ft_utf8_decode_strict(text, pos, cp, step, valid)
    if (.not. valid) cp = -1_int32
  end function code_point

  pure integer function width(text, pos)
    character(len=*), intent(in) :: text
    integer, intent(in) :: pos
    integer(int32) :: cp, step
    logical :: valid

    call ft_utf8_decode_strict(text, pos, cp, step, valid)
    width = 1
    if (valid) width = int(step)
  end function width

  !> Build an FNV-1a open-addressing hash table mapping "left right" -> 0-based rank.
  subroutine ft_bpe_merges_build(pool, offsets, n_merges, merges, status)
    character(len=*), intent(in) :: pool
    integer(int64), contiguous, intent(in) :: offsets(:)
    integer(int64), intent(in) :: n_merges
    type(ft_bpe_merges_t), intent(out) :: merges
    type(ft_status_t), intent(out) :: status
    integer(int64) :: cap, slot, step, h, s0, s1
    integer(int32) :: i

    if (n_merges < 0_int64 .or. n_merges > 16777216_int64) then
      status = ft_status_err(FT_ERR_LIMIT, "BPE merge count out of bounds")
      return
    end if

    merges%count = int(n_merges, int32)
    merges%pool = pool
    allocate (merges%offsets(n_merges + 1_int64))
    merges%offsets = offsets(1:n_merges + 1_int64)

    cap = 16_int64
    do while (cap < max(16_int64, 2_int64 * n_merges + 1_int64))
      cap = cap * 2_int64
    end do
    merges%ht_cap = cap
    allocate (merges%ht_slot(cap))
    merges%ht_slot = -1_int32

    do i = 0_int32, merges%count - 1_int32
      s0 = merges%offsets(i + 1)
      s1 = merges%offsets(i + 2) - 1_int64
      if (s1 < s0) cycle
      h = fnv1a_str(merges%pool(s0:s1))
      slot = iand(h, cap - 1_int64) + 1_int64
      do step = 1_int64, cap
        if (merges%ht_slot(slot) < 0_int32) then
          merges%ht_slot(slot) = i
          exit
        end if
        ! Keep lowest rank if duplicate merge string appears
        if (merge_matches(merges, merges%ht_slot(slot), merges%pool(s0:s1))) exit
        slot = slot + 1_int64
        if (slot > cap) slot = 1_int64
      end do
    end do

    status = ft_status_ok()
  end subroutine ft_bpe_merges_build

  pure logical function merge_matches(merges, rank0, key)
    type(ft_bpe_merges_t), intent(in) :: merges
    integer(int32), intent(in) :: rank0
    character(len=*), intent(in) :: key
    integer(int64) :: s0, s1

    s0 = merges%offsets(rank0 + 1)
    s1 = merges%offsets(rank0 + 2) - 1_int64
    if (s1 - s0 + 1_int64 /= int(len(key), int64)) then
      merge_matches = .false.
    else if (s1 < s0) then
      merge_matches = (len(key) == 0)
    else
      merge_matches = (merges%pool(s0:s1) == key)
    end if
  end function merge_matches

  !> Look up 0-based BPE merge rank for pair (left, right), or -1 if not a merge.
  pure integer(int32) function ft_bpe_merges_rank(merges, left, right) result(rank0)
    type(ft_bpe_merges_t), intent(in) :: merges
    character(len=*), intent(in) :: left, right
    character(len=len(left) + 1 + len(right)) :: key
    integer(int64) :: h, slot, step, cap
    integer(int32) :: cand

    rank0 = -1_int32
    if (merges%count <= 0_int32 .or. merges%ht_cap <= 0_int64) return
    key = left // " " // right
    cap = merges%ht_cap
    h = fnv1a_str(key)
    slot = iand(h, cap - 1_int64) + 1_int64
    do step = 1_int64, cap
      cand = merges%ht_slot(slot)
      if (cand < 0_int32) return
      if (merge_matches(merges, cand, key)) then
        rank0 = cand
        return
      end if
      slot = slot + 1_int64
      if (slot > cap) slot = 1_int64
    end do
  end function ft_bpe_merges_rank

  subroutine ft_bpe_merges_free(merges)
    type(ft_bpe_merges_t), intent(inout) :: merges

    merges%count = 0_int32
    merges%ht_cap = 0_int64
    if (allocated(merges%pool)) deallocate (merges%pool)
    if (allocated(merges%offsets)) deallocate (merges%offsets)
    if (allocated(merges%ht_slot)) deallocate (merges%ht_slot)
  end subroutine ft_bpe_merges_free

end module ft_bpe
