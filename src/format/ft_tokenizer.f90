!> Kernel K16 (Wave 2): SentencePiece tokenizer and detokenizer in 100%
!> standard Fortran 2018 (hand-written FNV-1a open-addressing hash table and
!> hand-written binary max-heap, zero external dependencies).
!>
!> Token ID convention: all public token IDs are 0-based int32 (matching GGUF
!> and llama.cpp). Conversion to 1-based Fortran array indices happens at one
!> boundary inside this module.
!>
!> Reference: llama.cpp b13043 src/llama-vocab.cpp (:96-235, :3656, :3791-3857,
!> :4233, :4436-4450) and docs/math/04-decoding.md section 4.4.
module ft_tokenizer
  use ft_kinds, only: int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, &
                       FT_ERR_INVALID_ARG
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_get_string, ft_gguf_get_int64, &
                     ft_gguf_get_bool, ft_gguf_find_kv, &
                     ft_gguf_read_string_array, ft_gguf_read_f32_array, &
                     ft_gguf_read_i32_array
  use ft_utf8, only: ft_display_text, ft_utf8_symbol_step, ft_utf8_incomplete_tail
  use ft_bpe, only: ft_bpe_merges_t, ft_bpe_encode_bytes, ft_bpe_decode_utf8, &
                    ft_bpe_pretokenize, ft_bpe_merges_build, ft_bpe_merges_rank, &
                    ft_bpe_merges_free, ft_bpe_split_rule, ft_bpe_adds_bos, &
                    ft_bpe_whole_words, FT_SPLIT_UNKNOWN
  implicit none
  private

  public :: FT_TOK_UNDEFINED, FT_TOK_NORMAL, FT_TOK_UNKNOWN, FT_TOK_CONTROL, &
            FT_TOK_USER_DEFINED, FT_TOK_UNUSED, FT_TOK_BYTE
  public :: ft_tokenizer_t, ft_detok_stream_t
  public :: ft_tokenizer_load_gguf, ft_tokenizer_free, ft_tokenizer_lookup
  public :: ft_tokenizer_is_eog
  public :: FT_THINK_NONE, FT_THINK_OPEN, FT_THINK_CLOSED
  public :: ft_tokenizer_token_text, ft_tokenizer_token_bytes
  public :: ft_tokenizer_encode, ft_tokenizer_detokenize
  public :: ft_detok_stream_init, ft_detok_stream_push, ft_detok_stream_flush
  public :: ft_fnv1a_hash32

  integer(int32), parameter :: FT_TOK_UNDEFINED    = 0_int32
  integer(int32), parameter :: FT_TOK_NORMAL       = 1_int32
  integer(int32), parameter :: FT_TOK_UNKNOWN      = 2_int32
  integer(int32), parameter :: FT_TOK_CONTROL      = 3_int32
  integer(int32), parameter :: FT_TOK_USER_DEFINED = 4_int32
  integer(int32), parameter :: FT_TOK_UNUSED       = 5_int32
  integer(int32), parameter :: FT_TOK_BYTE         = 6_int32

  integer(int64), parameter :: FNV_OFFSET_BASIS = 2166136261_int64
  integer(int64), parameter :: FNV_PRIME        = 16777619_int64
  integer(int64), parameter :: MASK32           = 4294967295_int64
  integer(int64), parameter :: MAX_INPUT_BYTES  = 16777216_int64

  ! UTF-8 U+2581 LOWER ONE EIGHTH BLOCK: bytes 0xE2 0x96 0x81
  character(len=3), parameter :: SPM_SPACE = char(226) // char(150) // char(129)

  ! What a chat template writes after the assistant's name when nothing is asked
  ! for: no thinking marks, an open block to think in, or an empty closed one.
  integer, parameter :: FT_THINK_NONE = 0, FT_THINK_OPEN = 1, FT_THINK_CLOSED = 2

  type :: ft_tokenizer_t
    logical :: loaded = .false.
    logical :: is_bpe = .false.
    integer(int32) :: vocab_size = 0_int32
    integer(int32) :: bos_id = 1_int32
    integer(int32) :: eos_id = 2_int32
    integer(int32) :: unk_id = 0_int32
    integer :: n_eog = 0
    integer(int32) :: eog_ids(16) = -1_int32
    logical :: add_bos_default = .true.
    logical :: add_eos_default = .false. ! the file asks for an end token, as embedding models do
    logical :: add_space_prefix = .true.
    integer :: think = FT_THINK_NONE  ! how the file's chat template opens a reply
    character(len=:), allocatable :: model_name
    character(len=:), allocatable :: pre_name
    character(len=:), allocatable :: pool
    integer(int64), allocatable :: offsets(:)
    real(real32), allocatable :: scores(:)
    integer(int32), allocatable :: token_types(:)
    integer(int32) :: byte_to_id(0:255) = -1_int32
    integer(int32), allocatable :: byte_val(:)
    integer(int64) :: ht_cap = 0_int64
    integer(int32), allocatable :: ht_slot(:)
    integer(int32), allocatable :: special_ids(:)
    logical :: opens_special(0:255) = .false. ! first bytes of those tokens
    integer(int64) :: vocab_hash(2) = 0_int64
    type(ft_bpe_merges_t) :: merges
  end type ft_tokenizer_t

  type :: ft_detok_stream_t
    character(len=:), allocatable :: pending
    logical :: strip_first_space = .false.
    logical :: started = .false.
  end type ft_detok_stream_t

  type :: spm_heap_t
    integer :: n = 0
    integer :: cap = 0
    integer, allocatable :: left(:)
    integer, allocatable :: right(:)
    integer, allocatable :: span_len(:)
    real(real32), allocatable :: score(:)
  end type spm_heap_t

  type :: bpe_heap_t
    integer :: n = 0
    integer :: cap = 0
    integer, allocatable :: left(:)
    integer, allocatable :: right(:)
    integer, allocatable :: span_len(:)
    integer(int32), allocatable :: rank(:)
  end type bpe_heap_t

contains

  !> 32-bit FNV-1a hash over raw bytes in masked int64 (no signed overflow).
  pure integer(int64) function ft_fnv1a_hash32(text) result(h)
    character(len=*), intent(in) :: text
    integer :: i
    integer(int64) :: b

    h = FNV_OFFSET_BASIS
    do i = 1, len(text)
      b = int(iand(iachar(text(i:i)), 255), int64)
      h = ieor(h, b)
      h = iand(h * FNV_PRIME, MASK32)
    end do
  end function ft_fnv1a_hash32

  !> Read the thinking default from the end of a chat template, which adds the
  !> opening of the reply. Only the two forms that write an open block count:
  !> asked for by name, so that an empty block is the default, or written unless
  !> refused.
  pure integer function think_default(template) result(think)
    character(len=*), intent(in) :: template
    character(len=*), parameter :: OPEN_BLOCK = "'<think>\n'"
    integer :: first

    think = FT_THINK_NONE
    first = index(template, "add_generation_prompt", back=.true.)
    if (first == 0) return
    if (index(template(first:), OPEN_BLOCK) == 0) return
    think = FT_THINK_OPEN
    if (index(template(first:), "enable_thinking is true") > 0) think = FT_THINK_CLOSED
  end function think_default

  subroutine ft_tokenizer_free(tok)
    type(ft_tokenizer_t), intent(inout) :: tok

    if (allocated(tok%model_name)) deallocate (tok%model_name)
    if (allocated(tok%pre_name)) deallocate (tok%pre_name)
    if (allocated(tok%pool)) deallocate (tok%pool)
    if (allocated(tok%offsets)) deallocate (tok%offsets)
    if (allocated(tok%scores)) deallocate (tok%scores)
    if (allocated(tok%token_types)) deallocate (tok%token_types)
    if (allocated(tok%byte_val)) deallocate (tok%byte_val)
    if (allocated(tok%ht_slot)) deallocate (tok%ht_slot)
    if (allocated(tok%special_ids)) deallocate (tok%special_ids)
    tok%opens_special = .false.
    call ft_bpe_merges_free(tok%merges)
    tok%loaded = .false.
    tok%is_bpe = .false.
    tok%vocab_size = 0_int32
    tok%ht_cap = 0_int64
    tok%byte_to_id = -1_int32
    tok%vocab_hash = 0_int64
  end subroutine ft_tokenizer_free

  !> Load a SentencePiece or Byte-level BPE vocabulary from an inspected GGUF v3 file.
  subroutine ft_tokenizer_load_gguf(info, tok, status)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_tokenizer_t), intent(out) :: tok
    type(ft_status_t), intent(out) :: status
    character(len=:), allocatable :: mname, pre_s, mpool, template
    integer(int64), allocatable :: moffs(:)
    integer(int64) :: vcount, mcount, ival, i, cap, n_spec, j
    integer(int32) :: bval
    logical :: found, bflag, named_bos, named_eos

    call ft_tokenizer_free(tok)

    call ft_gguf_get_string(info, "tokenizer.ggml.model", mname, found)
    if (.not. found) then
      mname = "llama"
    end if
    if (mname /= "llama" .and. mname /= "spm" .and. &
        mname /= "gpt2" .and. mname /= "bpe") then
      status = ft_status_err(FT_ERR_UNSUPPORTED, &
        "unsupported tokenizer model: " // mname)
      return
    end if
    tok%model_name = mname
    tok%is_bpe = (mname == "gpt2" .or. mname == "bpe")
    if (tok%is_bpe) then
      tok%add_bos_default = .false.
      tok%add_space_prefix = .false.
      call ft_gguf_get_string(info, "tokenizer.ggml.pre", pre_s, found)
      if (found .and. len(pre_s) > 0) then
        if (ft_bpe_split_rule(pre_s) == FT_SPLIT_UNKNOWN) then
          status = ft_status_err(FT_ERR_UNSUPPORTED, "unsupported tokenizer rule (tokenizer.ggml.pre): " // &
                                 ft_display_text(pre_s, .true.))
          return
        end if
        tok%pre_name = pre_s
      else
        tok%pre_name = "default"
      end if
    else
      tok%add_bos_default = .true.
      tok%add_space_prefix = .true.
      tok%pre_name = ""
    end if

    call ft_gguf_read_string_array(info, "tokenizer.ggml.tokens", &
                                   tok%offsets, tok%pool, vcount, status)
    if (.not. ft_is_ok(status)) then
      call ft_tokenizer_free(tok)
      return
    end if
    if (vcount <= 0_int64 .or. vcount > int(huge(0_int32), int64)) then
      status = ft_status_err(FT_ERR_FORMAT, "invalid vocabulary size")
      call ft_tokenizer_free(tok)
      return
    end if
    tok%vocab_size = int(vcount, int32)

    if (ft_gguf_find_kv(info, "tokenizer.ggml.scores") > 0_int64) then
      call ft_gguf_read_f32_array(info, "tokenizer.ggml.scores", tok%scores, status)
      if (.not. ft_is_ok(status)) then
        call ft_tokenizer_free(tok)
        return
      end if
      if (size(tok%scores, kind=int64) /= vcount) then
        status = ft_status_err(FT_ERR_FORMAT, "tokenizer scores length /= vocab size")
        call ft_tokenizer_free(tok)
        return
      end if
    else
      allocate (tok%scores(vcount))
      tok%scores = 0.0_real32
    end if

    if (ft_gguf_find_kv(info, "tokenizer.ggml.token_type") > 0_int64) then
      call ft_gguf_read_i32_array(info, "tokenizer.ggml.token_type", &
                                  tok%token_types, status)
      if (.not. ft_is_ok(status)) then
        call ft_tokenizer_free(tok)
        return
      end if
      if (size(tok%token_types, kind=int64) /= vcount) then
        status = ft_status_err(FT_ERR_FORMAT, "tokenizer token_type length /= vocab size")
        call ft_tokenizer_free(tok)
        return
      end if
    else
      allocate (tok%token_types(vcount))
      tok%token_types = FT_TOK_NORMAL
    end if

    ! Files made for these rules may leave the setting out and expect the token.
    if (tok%is_bpe) tok%add_bos_default = ft_bpe_adds_bos(tok%pre_name)

    call ft_gguf_get_int64(info, "tokenizer.ggml.bos_token_id", ival, found)
    named_bos = found
    if (found) then
      if (ival < 0_int64 .or. ival >= vcount) then
        status = ft_status_err(FT_ERR_FORMAT, "bos_token_id out of range")
        call ft_tokenizer_free(tok)
        return
      end if
      tok%bos_id = int(ival, int32)
    else
      tok%bos_id = min(merge(11_int32, 1_int32, tok%is_bpe), tok%vocab_size - 1_int32)
    end if

    call ft_gguf_get_int64(info, "tokenizer.ggml.eos_token_id", ival, found)
    named_eos = found
    if (found) then
      if (ival < 0_int64 .or. ival >= vcount) then
        status = ft_status_err(FT_ERR_FORMAT, "eos_token_id out of range")
        call ft_tokenizer_free(tok)
        return
      end if
      tok%eos_id = int(ival, int32)
    else
      tok%eos_id = min(merge(11_int32, 2_int32, tok%is_bpe), tok%vocab_size - 1_int32)
    end if

    call ft_gguf_get_int64(info, "tokenizer.ggml.unknown_token_id", ival, found)
    if (found) then
      if (ival < 0_int64 .or. ival >= vcount) then
        status = ft_status_err(FT_ERR_FORMAT, "unknown_token_id out of range")
        call ft_tokenizer_free(tok)
        return
      end if
      tok%unk_id = int(ival, int32)
    else
      tok%unk_id = 0_int32
    end if

    call ft_gguf_get_string(info, "tokenizer.chat_template", template, found)
    if (found) tok%think = think_default(template)
    call ft_gguf_get_bool(info, "tokenizer.ggml.add_eos_token", bflag, found)
    if (found) tok%add_eos_default = bflag
    call ft_gguf_get_bool(info, "tokenizer.ggml.add_bos_token", bflag, found)
    if (found) tok%add_bos_default = bflag
    ! A vocabulary too small for llama.cpp's default id has no such token.
    if (.not. named_bos .and. tok%is_bpe .and. vcount <= 11_int64) tok%add_bos_default = .false.
    if (.not. named_eos .and. tok%is_bpe .and. vcount <= 11_int64) tok%add_eos_default = .false.
    call ft_gguf_get_bool(info, "tokenizer.ggml.add_space_prefix", bflag, found)
    if (found) tok%add_space_prefix = bflag

    if (tok%is_bpe .and. ft_gguf_find_kv(info, "tokenizer.ggml.merges") > 0_int64) then
      call ft_gguf_read_string_array(info, "tokenizer.ggml.merges", &
                                     moffs, mpool, mcount, status)
      if (.not. ft_is_ok(status)) then
        call ft_tokenizer_free(tok)
        return
      end if
      call ft_bpe_merges_build(mpool, moffs, mcount, tok%merges, status)
      if (allocated(moffs)) deallocate (moffs)
      if (allocated(mpool)) deallocate (mpool)
      if (.not. ft_is_ok(status)) then
        call ft_tokenizer_free(tok)
        return
      end if
    end if

    ! Build byte fallback lookup table and per-token byte value cache
    allocate (tok%byte_val(vcount))
    tok%byte_val = -1_int32
    tok%byte_to_id = -1_int32
    n_spec = 0_int64

    do i = 1_int64, vcount
      if (tok%token_types(i) == FT_TOK_USER_DEFINED .or. tok%token_types(i) == FT_TOK_NORMAL) then
        if (is_control_name(tok%pool(tok%offsets(i):tok%offsets(i + 1_int64) - 1_int64))) &
          tok%token_types(i) = FT_TOK_CONTROL
      end if
      call parse_byte_token(tok%pool(tok%offsets(i):tok%offsets(i + 1_int64) - 1_int64), &
                            bval, found)
      if (found) then
        tok%byte_val(i) = bval
        if (tok%byte_to_id(bval) < 0_int32 .or. tok%token_types(i) == FT_TOK_BYTE) then
          tok%byte_to_id(bval) = int(i - 1_int64, int32)
        end if
      end if
      if ((tok%token_types(i) == FT_TOK_CONTROL .or. &
           tok%token_types(i) == FT_TOK_USER_DEFINED) .and. &
          tok%offsets(i + 1_int64) > tok%offsets(i)) then
        n_spec = n_spec + 1_int64
      end if
    end do

    ! Collect special/user-defined tokens sorted longest-first for partitioning
    allocate (tok%special_ids(n_spec))
    j = 0_int64
    do i = 1_int64, vcount
      if ((tok%token_types(i) == FT_TOK_CONTROL .or. &
           tok%token_types(i) == FT_TOK_USER_DEFINED) .and. &
          tok%offsets(i + 1_int64) > tok%offsets(i)) then
        j = j + 1_int64
        tok%special_ids(j) = int(i - 1_int64, int32)
        tok%opens_special(iand(iachar(tok%pool(tok%offsets(i):tok%offsets(i))), 255)) = .true.
      end if
    end do
    call sort_specials_by_len_desc(tok%special_ids, tok%offsets)

    ! Build open-addressing hash table (power-of-two capacity >= 2 * vocab_size)
    cap = 16_int64
    do while (cap < vcount * 2_int64)
      cap = cap * 2_int64
    end do
    tok%ht_cap = cap
    allocate (tok%ht_slot(cap))
    tok%ht_slot = -1_int32

    do i = 1_int64, vcount
      if (tok%token_types(i) == FT_TOK_UNUSED) cycle
      call ht_insert(tok, int(i - 1_int64, int32))
    end do

    tok%loaded = .true.

    ! Populate multi-EOG stop set (eos_id, eot_token_id, and standard control EOG markers)
    tok%n_eog = 0
    tok%eog_ids = -1_int32
    call add_eog_id(tok, tok%eos_id)
    call ft_gguf_get_int64(info, "tokenizer.ggml.eot_token_id", ival, found)
    if (found .and. ival >= 0_int64 .and. ival < vcount) call add_eog_id(tok, int(ival, int32))
    call add_eog_token_by_name(tok, "<|im_end|>")
    call add_eog_token_by_name(tok, "<|eot_id|>")
    call add_eog_token_by_name(tok, "<|endoftext|>")
    call add_eog_token_by_name(tok, "<|end_of_text|>")
    call add_eog_token_by_name(tok, "<end_of_turn>")

    tok%vocab_hash = compute_vocab_hash(tok)
    status = ft_status_ok()
  end subroutine ft_tokenizer_load_gguf

  pure function compute_vocab_hash(tok) result(sig)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int64) :: sig(2)
    integer(int64), parameter :: BASIS2 = 1469598103_int64
    integer(int64), parameter :: PRIME2 = 16777639_int64
    integer(int64) :: h1, h2, i, v, n_pool
    integer :: k

    h1 = FNV_OFFSET_BASIS
    h2 = BASIS2
    call mix_word(h1, h2, merge(1_int64, 0_int64, tok%is_bpe))
    call mix_word(h1, h2, iand(int(tok%vocab_size, int64), MASK32))
    call mix_word(h1, h2, int(tok%n_eog, int64))
    do k = 1, tok%n_eog
      call mix_word(h1, h2, iand(int(tok%eog_ids(k), int64), MASK32))
    end do
    if (allocated(tok%token_types)) then
      do i = 1_int64, size(tok%token_types, kind=int64)
        call mix_word(h1, h2, iand(int(tok%token_types(i), int64), MASK32))
      end do
    end if
    if (allocated(tok%offsets)) then
      do i = 1_int64, size(tok%offsets, kind=int64)
        call mix_word(h1, h2, iand(tok%offsets(i), MASK32))
      end do
    end if
    if (allocated(tok%pool)) then
      n_pool = int(len(tok%pool), int64)
      call mix_word(h1, h2, iand(n_pool, MASK32))
      do i = 1_int64, n_pool
        v = int(iachar(tok%pool(i:i)), int64)
        h1 = iand(ieor(h1, v) * FNV_PRIME, MASK32)
        h2 = iand(ieor(h2, v) * PRIME2, MASK32)
      end do
    end if
    if (h1 == 0_int64 .and. h2 == 0_int64) h1 = 1_int64
    sig = [h1, h2]
  contains
    pure subroutine mix_word(a, b, w)
      integer(int64), intent(inout) :: a, b
      integer(int64), intent(in) :: w
      a = iand(ieor(a, w) * FNV_PRIME, MASK32)
      b = iand(ieor(b, w) * PRIME2, MASK32)
    end subroutine mix_word
  end function compute_vocab_hash

  subroutine add_eog_id(tok, id0)
    type(ft_tokenizer_t), intent(inout) :: tok
    integer(int32), intent(in) :: id0
    integer :: k

    if (id0 < 0_int32 .or. id0 >= tok%vocab_size) return
    do k = 1, tok%n_eog
      if (tok%eog_ids(k) == id0) return
    end do
    if (tok%n_eog < size(tok%eog_ids)) then
      tok%n_eog = tok%n_eog + 1
      tok%eog_ids(tok%n_eog) = id0
    end if
  end subroutine add_eog_id

  subroutine add_eog_token_by_name(tok, name)
    type(ft_tokenizer_t), intent(inout) :: tok
    character(len=*), intent(in) :: name
    integer(int32) :: id0

    id0 = ft_tokenizer_lookup(tok, name)
    if (id0 >= 0_int32) call add_eog_id(tok, id0)
  end subroutine add_eog_token_by_name

  !> Return true if id0 is an end-of-generation token (eos_id, eot_id, <|im_end|>, etc.).
  pure logical function ft_tokenizer_is_eog(tok, id0) result(is_eog)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: id0
    integer :: k

    is_eog = .false.
    if (id0 < 0_int32) return
    if (id0 == tok%eos_id) then
      is_eog = .true.
      return
    end if
    do k = 1, tok%n_eog
      if (tok%eog_ids(k) == id0) then
        is_eog = .true.
        return
      end if
    end do
  end function ft_tokenizer_is_eog

  subroutine ht_insert(tok, id0)
    type(ft_tokenizer_t), intent(inout) :: tok
    integer(int32), intent(in) :: id0
    integer(int64) :: idx1, s0, e0, slot, mask, probe
    integer(int32) :: cur

    idx1 = int(id0, int64) + 1_int64
    s0 = tok%offsets(idx1)
    e0 = tok%offsets(idx1 + 1_int64) - 1_int64
    mask = tok%ht_cap - 1_int64
    slot = iand(ft_fnv1a_hash32(tok%pool(s0:e0)), mask) + 1_int64

    do probe = 1_int64, tok%ht_cap
      cur = tok%ht_slot(slot)
      if (cur < 0_int32) then
        tok%ht_slot(slot) = id0
        return
      end if
      if (token_matches_slice(tok, cur, tok%pool(s0:e0))) then
        return
      end if
      slot = iand(slot, mask) + 1_int64
    end do
  end subroutine ht_insert

  pure logical function token_matches_slice(tok, id0, text)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: id0
    character(len=*), intent(in) :: text
    integer(int64) :: idx1, s0, e0

    idx1 = int(id0, int64) + 1_int64
    s0 = tok%offsets(idx1)
    e0 = tok%offsets(idx1 + 1_int64) - 1_int64
    if (e0 - s0 + 1_int64 /= int(len(text), int64)) then
      token_matches_slice = .false.
    else if (len(text) == 0) then
      token_matches_slice = .true.
    else
      token_matches_slice = (tok%pool(s0:e0) == text)
    end if
  end function token_matches_slice

  !> Look up exact byte string in vocabulary. Returns 0-based token ID or -1.
  pure integer(int32) function ft_tokenizer_lookup(tok, text) result(id0)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: text
    integer(int64) :: mask, slot, probe
    integer(int32) :: cur

    id0 = -1_int32
    if (.not. tok%loaded .or. tok%ht_cap <= 0_int64) return

    mask = tok%ht_cap - 1_int64
    slot = iand(ft_fnv1a_hash32(text), mask) + 1_int64
    do probe = 1_int64, tok%ht_cap
      cur = tok%ht_slot(slot)
      if (cur < 0_int32) return
      if (token_matches_slice(tok, cur, text)) then
        id0 = cur
        return
      end if
      slot = iand(slot, mask) + 1_int64
    end do
  end function ft_tokenizer_lookup

  !> Return raw vocabulary string for 0-based token ID.
  pure subroutine ft_tokenizer_token_text(tok, id0, text, status)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: id0
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t), intent(out) :: status
    integer(int64) :: idx1, s0, e0

    text = ""
    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if
    if (id0 < 0_int32 .or. id0 >= tok%vocab_size) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token ID out of vocabulary range")
      return
    end if
    idx1 = int(id0, int64) + 1_int64
    s0 = tok%offsets(idx1)
    e0 = tok%offsets(idx1 + 1_int64) - 1_int64
    if (e0 >= s0) text = tok%pool(s0:e0)
    status = ft_status_ok()
  end subroutine ft_tokenizer_token_text

  !> Encode raw input bytes into 0-based SentencePiece token IDs.
  subroutine ft_tokenizer_encode(tok, text, add_bos, parse_special, token_ids, status)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: text
    logical, intent(in) :: add_bos, parse_special
    integer(int32), allocatable, intent(out) :: token_ids(:)
    type(ft_status_t), intent(out) :: status
    integer(int32), allocatable :: out_buf(:)
    integer :: out_n, out_cap, pos, frag_start, match_len, n_in
    integer(int32) :: match_id

    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if
    n_in = len(text)
    if (int(n_in, int64) > MAX_INPUT_BYTES) then
      status = ft_status_err(FT_ERR_LIMIT, "input text exceeds tokenizer size limit")
      return
    end if

    out_cap = max(16, n_in + 2)
    allocate (out_buf(out_cap))
    out_n = 0

    if (add_bos) call append_id(out_buf, out_n, out_cap, tok%bos_id)

    ! Tokens that the user of the vocabulary defined are cut out of any text.
    ! Control tokens are cut out only on request, so that text cannot forge one.
    frag_start = 1
    pos = 1
    do while (pos <= n_in)
      match_id = -1_int32
      if (tok%opens_special(iand(iachar(text(pos:pos)), 255))) then
        call match_special_at(tok, text, pos, parse_special, match_id, match_len)
      end if
      if (match_id < 0_int32) then
        pos = pos + 1
        cycle
      end if
      call encode_fragment(tok, text(frag_start:pos - 1), out_buf, out_n, out_cap)
      call append_id(out_buf, out_n, out_cap, match_id)
      pos = pos + match_len
      frag_start = pos
    end do
    call encode_fragment(tok, text(frag_start:n_in), out_buf, out_n, out_cap)

    allocate (token_ids(out_n))
    if (out_n > 0) token_ids(1:out_n) = out_buf(1:out_n)
    deallocate (out_buf)
    status = ft_status_ok()
  end subroutine ft_tokenizer_encode

  subroutine encode_fragment(tok, frag, out_buf, out_n, out_cap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: frag
    integer(int32), allocatable, intent(inout) :: out_buf(:)
    integer, intent(inout) :: out_n, out_cap

    if (len(frag) == 0) return
    if (tok%is_bpe) then
      call encode_bpe_fragment(tok, frag, out_buf, out_n, out_cap)
    else
      call encode_spm_fragment(tok, frag, out_buf, out_n, out_cap)
    end if
  end subroutine encode_fragment

  !> Core SentencePiece greedy score-ordered merge loop on one text fragment.
  subroutine encode_spm_fragment(tok, frag, out_buf, out_n, out_cap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: frag
    integer(int32), allocatable, intent(inout) :: out_buf(:)
    integer, intent(inout) :: out_n, out_cap
    character(len=:), allocatable :: work
    integer, allocatable :: sym_start(:), sym_len(:), sym_prev(:), sym_next(:)
    integer :: n_work, n_sym, p, step, i, l, r, cand_sz, k
    integer(int32) :: tid, b_u8, bid
    type(spm_heap_t) :: heap

    if (len(frag) == 0) return

    call preprocess_spm(frag, tok%add_space_prefix, work)
    n_work = len(work)
    if (n_work == 0) return

    ! Count initial UTF-8 symbols using llama.cpp's exact lead-byte nibble table
    n_sym = 0
    p = 1
    do while (p <= n_work)
      step = int(ft_utf8_symbol_step(work, p))
      if (step <= 0) exit
      n_sym = n_sym + 1
      p = p + step
    end do

    allocate (sym_start(n_sym), sym_len(n_sym), sym_prev(n_sym), sym_next(n_sym))
    p = 1
    do i = 1, n_sym
      step = int(ft_utf8_symbol_step(work, p))
      sym_start(i) = p
      sym_len(i) = step
      sym_prev(i) = i - 1
      if (i < n_sym) then
        sym_next(i) = i + 1
      else
        sym_next(i) = 0
      end if
      p = p + step
    end do

    call heap_init(heap, max(16, 2 * n_sym))
    do i = 1, n_sym - 1
      call try_add_bigram(tok, work, sym_start, sym_len, i, i + 1, heap)
    end do

    ! Merge loop: highest score first, ties broken by smaller left index
    do while (heap%n > 0)
      call heap_pop(heap, l, r, cand_sz)
      if (sym_len(l) == 0 .or. sym_len(r) == 0) cycle
      if (sym_next(l) /= r) cycle
      if (sym_len(l) + sym_len(r) /= cand_sz) cycle

      sym_len(l) = sym_len(l) + sym_len(r)
      sym_len(r) = 0
      sym_next(l) = sym_next(r)
      if (sym_next(r) > 0) sym_prev(sym_next(r)) = l

      if (sym_prev(l) > 0) then
        call try_add_bigram(tok, work, sym_start, sym_len, sym_prev(l), l, heap)
      end if
      if (sym_next(l) > 0) then
        call try_add_bigram(tok, work, sym_start, sym_len, l, sym_next(l), heap)
      end if
    end do
    call heap_free(heap)

    ! Emit final symbols with byte fallback for unknown symbols
    i = 1
    do while (i > 0)
      if (sym_len(i) > 0) then
        tid = ft_tokenizer_lookup(tok, work(sym_start(i):sym_start(i) + sym_len(i) - 1))
        if (tid >= 0_int32) then
          call append_id(out_buf, out_n, out_cap, tid)
        else
          do k = sym_start(i), sym_start(i) + sym_len(i) - 1
            b_u8 = iand(iachar(work(k:k)), 255_int32)
            bid = tok%byte_to_id(b_u8)
            if (bid >= 0_int32) then
              call append_id(out_buf, out_n, out_cap, bid)
            else
              call append_id(out_buf, out_n, out_cap, tok%unk_id)
            end if
          end do
        end if
      end if
      i = sym_next(i)
    end do

    deallocate (sym_start, sym_len, sym_prev, sym_next)
  end subroutine encode_spm_fragment

  subroutine try_add_bigram(tok, work, sym_start, sym_len, l, r, heap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: work
    integer, intent(in) :: sym_start(:), sym_len(:), l, r
    type(spm_heap_t), intent(inout) :: heap
    integer :: tot_len
    integer(int32) :: tid

    if (l <= 0 .or. r <= 0) return
    if (sym_len(l) == 0 .or. sym_len(r) == 0) return
    tot_len = sym_len(l) + sym_len(r)
    tid = ft_tokenizer_lookup(tok, work(sym_start(l):sym_start(l) + tot_len - 1))
    if (tid < 0_int32) return
    call heap_push(heap, l, r, tot_len, tok%scores(int(tid, int64) + 1_int64))
  end subroutine try_add_bigram

  !> Replace ASCII spaces with U+2581 and prepend U+2581 when requested.
  pure subroutine preprocess_spm(frag, add_prefix, work)
    character(len=*), intent(in) :: frag
    logical, intent(in) :: add_prefix
    character(len=:), allocatable, intent(out) :: work
    integer :: i, n, out_len, p

    n = len(frag)
    out_len = 0
    if (add_prefix .and. n > 0) out_len = 3
    do i = 1, n
      if (frag(i:i) == ' ') then
        out_len = out_len + 3
      else
        out_len = out_len + 1
      end if
    end do

    allocate (character(len=out_len) :: work)
    p = 1
    if (add_prefix .and. n > 0) then
      work(1:3) = SPM_SPACE
      p = 4
    end if
    do i = 1, n
      if (frag(i:i) == ' ') then
        work(p:p + 2) = SPM_SPACE
        p = p + 3
      else
        work(p:p) = frag(i:i)
        p = p + 1
      end if
    end do
  end subroutine preprocess_spm

  !> Detokenize a sequence of 0-based token IDs into raw output bytes.
  !> SentencePiece models start a text with a space that is not part of it. Set
  !> continuation when the tokens follow other text, to keep that space.
  subroutine ft_tokenizer_detokenize(tok, token_ids, text, status, include_special, continuation)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: token_ids(:)
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: include_special, continuation
    logical :: inc_spec, strip
    type(ft_detok_stream_t) :: ds
    character(len=:), allocatable :: piece, tail
    integer :: i

    text = ""
    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if

    inc_spec = .false.
    if (present(include_special)) inc_spec = include_special

    strip = tok%add_space_prefix
    if (present(continuation)) strip = strip .and. .not. continuation
    call ft_detok_stream_init(ds, strip)
    do i = 1, size(token_ids)
      call ft_detok_stream_push(tok, ds, token_ids(i), piece, status, inc_spec)
      if (.not. ft_is_ok(status)) return
      if (len(piece) > 0) text = text // piece
    end do
    call ft_detok_stream_flush(ds, tail)
    if (len(tail) > 0) text = text // tail
    status = ft_status_ok()
  end subroutine ft_tokenizer_detokenize

  !> Return the exact bytes one token writes, control tokens included. Bytes may
  !> stop inside a UTF-8 character, and a leading space is kept.
  subroutine ft_tokenizer_token_bytes(tok, id0, bytes, status)
    type(ft_tokenizer_t), intent(in) :: tok
    integer(int32), intent(in) :: id0
    character(len=:), allocatable, intent(out) :: bytes
    type(ft_status_t), intent(out) :: status
    integer(int64) :: idx1, s0, e0

    bytes = ""
    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if
    if (id0 < 0_int32 .or. id0 >= tok%vocab_size) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token ID out of vocabulary range")
      return
    end if
    status = ft_status_ok()
    idx1 = int(id0, int64) + 1_int64
    if (tok%is_bpe) then
      s0 = tok%offsets(idx1)
      e0 = tok%offsets(idx1 + 1_int64) - 1_int64
      if (e0 >= s0) then
        if (tok%token_types(idx1) == FT_TOK_CONTROL .or. &
            tok%token_types(idx1) == FT_TOK_USER_DEFINED) then
          bytes = tok%pool(s0:e0)
        else
          bytes = ft_bpe_decode_utf8(tok%pool(s0:e0))
        end if
      else
        bytes = ""
      end if
    else if (tok%byte_val(idx1) >= 0_int32) then
      bytes = char(tok%byte_val(idx1))
    else
      s0 = tok%offsets(idx1)
      e0 = tok%offsets(idx1 + 1_int64) - 1_int64
      if (e0 >= s0) then
        call replace_spm_spaces(tok%pool(s0:e0), bytes)
      else
        bytes = ""
      end if
    end if
  end subroutine ft_tokenizer_token_bytes

  pure subroutine ft_detok_stream_init(ds, strip_first_space)
    type(ft_detok_stream_t), intent(out) :: ds
    logical, intent(in) :: strip_first_space

    ds%pending = ""
    ds%strip_first_space = strip_first_space
    ds%started = .false.
  end subroutine ft_detok_stream_init

  !> Push one 0-based token ID into a streaming detokenizer, emitting only
  !> complete UTF-8 prefixes and buffering any incomplete trailing bytes.
  subroutine ft_detok_stream_push(tok, ds, id0, emitted, status, include_special)
    type(ft_tokenizer_t), intent(in) :: tok
    type(ft_detok_stream_t), intent(inout) :: ds
    integer(int32), intent(in) :: id0
    character(len=:), allocatable, intent(out) :: emitted
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: include_special
    logical :: inc_spec
    integer(int64) :: idx1
    character(len=:), allocatable :: decoded, combined
    integer :: tail, n_comb

    emitted = ""
    if (.not. tok%loaded) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tokenizer is not loaded")
      return
    end if
    if (id0 < 0_int32 .or. id0 >= tok%vocab_size) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "token ID out of vocabulary range")
      return
    end if

    inc_spec = .false.
    if (present(include_special)) inc_spec = include_special
    idx1 = int(id0, int64) + 1_int64

    if (tok%token_types(idx1) == FT_TOK_CONTROL .and. .not. inc_spec) then
      status = ft_status_ok()
      return
    end if

    call ft_tokenizer_token_bytes(tok, id0, decoded, status)
    if (.not. ft_is_ok(status)) return

    if (.not. ds%started .and. len(decoded) > 0) then
      ds%started = .true.
      if (ds%strip_first_space .and. decoded(1:1) == ' ') then
        if (len(decoded) > 1) then
          decoded = decoded(2:)
        else
          decoded = ""
        end if
      end if
    end if

    combined = ds%pending // decoded
    n_comb = len(combined)
    tail = int(ft_utf8_incomplete_tail(combined))
    if (tail > 0 .and. tail <= n_comb) then
      if (n_comb > tail) emitted = combined(1:n_comb - tail)
      ds%pending = combined(n_comb - tail + 1:n_comb)
    else
      emitted = combined
      ds%pending = ""
    end if
    status = ft_status_ok()
  end subroutine ft_detok_stream_push

  pure subroutine ft_detok_stream_flush(ds, tail)
    type(ft_detok_stream_t), intent(inout) :: ds
    character(len=:), allocatable, intent(out) :: tail

    if (allocated(ds%pending)) then
      tail = ds%pending
    else
      tail = ""
    end if
    ds%pending = ""
  end subroutine ft_detok_stream_flush

  pure subroutine replace_spm_spaces(src, dst)
    character(len=*), intent(in) :: src
    character(len=:), allocatable, intent(out) :: dst
    integer :: n, i, out_len, p

    n = len(src)
    out_len = 0
    i = 1
    do while (i <= n)
      if (i + 2 <= n) then
        if (src(i:i + 2) == SPM_SPACE) then
          out_len = out_len + 1
          i = i + 3
          cycle
        end if
      end if
      out_len = out_len + 1
      i = i + 1
    end do

    allocate (character(len=out_len) :: dst)
    p = 1
    i = 1
    do while (i <= n)
      if (i + 2 <= n) then
        if (src(i:i + 2) == SPM_SPACE) then
          dst(p:p) = ' '
          p = p + 1
          i = i + 3
          cycle
        end if
      end if
      dst(p:p) = src(i:i)
      p = p + 1
      i = i + 1
    end do
  end subroutine replace_spm_spaces

  pure subroutine parse_byte_token(text, bval, ok)
    character(len=*), intent(in) :: text
    integer(int32), intent(out) :: bval
    logical, intent(out) :: ok
    integer(int32) :: hi, lo

    bval = -1_int32
    ok = .false.
    if (len(text) /= 6) return
    if (text(1:3) /= "<0x" .or. text(6:6) /= ">") return
    hi = hex_nibble(text(4:4))
    lo = hex_nibble(text(5:5))
    if (hi < 0_int32 .or. lo < 0_int32) return
    bval = ior(ishft(hi, 4), lo)
    ok = .true.
  end subroutine parse_byte_token

  pure integer(int32) function hex_nibble(ch)
    character(len=1), intent(in) :: ch
    integer :: c

    c = iachar(ch)
    if (c >= iachar('0') .and. c <= iachar('9')) then
      hex_nibble = int(c - iachar('0'), int32)
    else if (c >= iachar('A') .and. c <= iachar('F')) then
      hex_nibble = int(10 + c - iachar('A'), int32)
    else if (c >= iachar('a') .and. c <= iachar('f')) then
      hex_nibble = int(10 + c - iachar('a'), int32)
    else
      hex_nibble = -1_int32
    end if
  end function hex_nibble

  !> Some files give the tokens that shape a chat or end a text another type.
  !> They are control tokens whatever the file says, so that text cannot forge
  !> them. llama.cpp corrects the same names, except the ones that open a turn.
  pure logical function is_control_name(name)
    character(len=*), intent(in) :: name
    character(len=*), parameter :: BAR = char(239) // char(189) // char(156) ! U+FF5C
    character(len=*), parameter :: LOW = char(226) // char(150) // char(129) ! U+2581

    is_control_name = .false.
    if (len(name) < 4 .or. len(name) > 32) return
    if (scan(name(1:1), "<[_") == 0) return
    select case (name)
    case ("<|im_start|>", "<|start_header_id|>", "<|end_header_id|>", "<|begin_of_text|>", &
          "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|eot|>", "<|end|>", "<|return|>", "<|call|>", &
          "<|calls|>", "<|flush|>", "<|endoftext|>", "<|end_of_text|>", "<end_of_turn>", &
          "<end_of_utterance>", "</s>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<eos>", &
          "<turn|>", "<|tool_response>", &
          "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<PRE>", "<|code_prefix|>", "<|prefix|>", &
          "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<SUF>", "<|code_suffix|>", "<|suffix|>", &
          "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<MID>", "<|code_middle|>", "<|middle|>", &
          "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]", &
          "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>", "<|file_sep|>")
      is_control_name = .true.
    case default
      is_control_name = name == "<" // BAR // "end" // LOW // "of" // LOW // "sentence" // BAR // ">" .or. &
        name == "<" // BAR // "begin" // LOW // "of" // LOW // "sentence" // BAR // ">" .or. &
        name == "<" // BAR // "fim" // LOW // "begin" // BAR // ">" .or. &
        name == "<" // BAR // "fim" // LOW // "hole" // BAR // ">" .or. &
        name == "<" // BAR // "fim" // LOW // "end" // BAR // ">"
    end select
  end function is_control_name

  pure subroutine match_special_at(tok, text, pos, controls, match_id, match_len)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: text
    integer, intent(in) :: pos
    logical, intent(in) :: controls
    integer(int32), intent(out) :: match_id
    integer, intent(out) :: match_len
    integer :: i, slen, n_in
    integer(int64) :: idx1, s0, e0

    match_id = -1_int32
    match_len = 0
    n_in = len(text)
    do i = 1, size(tok%special_ids)
      idx1 = int(tok%special_ids(i), int64) + 1_int64
      if (.not. controls .and. tok%token_types(idx1) == FT_TOK_CONTROL) cycle
      s0 = tok%offsets(idx1)
      e0 = tok%offsets(idx1 + 1_int64) - 1_int64
      slen = int(e0 - s0 + 1_int64)
      if (slen > 0 .and. pos + slen - 1 <= n_in) then
        if (text(pos:pos + slen - 1) == tok%pool(s0:e0)) then
          match_id = tok%special_ids(i)
          match_len = slen
          return
        end if
      end if
    end do
  end subroutine match_special_at

  !> Longest first, equal lengths in file order. A file can hold many of these.
  pure subroutine sort_specials_by_len_desc(ids, offsets)
    integer(int32), intent(inout) :: ids(:)
    integer(int64), intent(in) :: offsets(:)
    integer(int32), allocatable :: work(:)
    integer :: n, width, lo, mid, hi, a, b, k
    logical :: left

    n = size(ids)
    allocate (work(n))
    width = 1
    do while (width < n)
      do lo = 1, n, 2 * width
        mid = min(lo + width, n + 1)
        hi = min(lo + 2 * width, n + 1)
        a = lo
        b = mid
        do k = lo, hi - 1
          left = b >= hi
          if (.not. left .and. a < mid) left = piece_len(ids(a)) >= piece_len(ids(b))
          if (left) then
            work(k) = ids(a)
            a = a + 1
          else
            work(k) = ids(b)
            b = b + 1
          end if
        end do
      end do
      ids = work
      width = 2 * width
    end do
  contains
    pure integer(int64) function piece_len(id)
      integer(int32), intent(in) :: id
      piece_len = offsets(int(id, int64) + 2_int64) - offsets(int(id, int64) + 1_int64)
    end function piece_len
  end subroutine sort_specials_by_len_desc

  subroutine append_id(buf, n, cap, id0)
    integer(int32), allocatable, intent(inout) :: buf(:)
    integer, intent(inout) :: n, cap
    integer(int32), intent(in) :: id0
    integer(int32), allocatable :: tmp(:)

    if (n >= cap) then
      cap = max(16, cap * 2)
      allocate (tmp(cap))
      if (n > 0) tmp(1:n) = buf(1:n)
      call move_alloc(tmp, buf)
    end if
    n = n + 1
    buf(n) = id0
  end subroutine append_id

  ! --- Hand-written max binary heap keyed (score DESC, left ASC) ---

  pure logical function heap_higher(sc_a, l_a, sc_b, l_b)
    real(real32), intent(in) :: sc_a, sc_b
    integer, intent(in) :: l_a, l_b

    heap_higher = (sc_a > sc_b) .or. &
                  ((sc_a >= sc_b .and. sc_a <= sc_b) .and. l_a < l_b)
  end function heap_higher

  subroutine heap_init(h, cap)
    type(spm_heap_t), intent(out) :: h
    integer, intent(in) :: cap

    h%n = 0
    h%cap = max(16, cap)
    allocate (h%left(h%cap), h%right(h%cap), h%span_len(h%cap), h%score(h%cap))
  end subroutine heap_init

  subroutine heap_free(h)
    type(spm_heap_t), intent(inout) :: h

    if (allocated(h%left)) deallocate (h%left)
    if (allocated(h%right)) deallocate (h%right)
    if (allocated(h%span_len)) deallocate (h%span_len)
    if (allocated(h%score)) deallocate (h%score)
    h%n = 0
    h%cap = 0
  end subroutine heap_free

  subroutine heap_grow(h)
    type(spm_heap_t), intent(inout) :: h
    integer :: new_cap
    integer, allocatable :: tl(:), tr(:), ts(:)
    real(real32), allocatable :: tsc(:)

    new_cap = max(16, h%cap * 2)
    allocate (tl(new_cap), tr(new_cap), ts(new_cap), tsc(new_cap))
    if (h%n > 0) then
      tl(1:h%n) = h%left(1:h%n)
      tr(1:h%n) = h%right(1:h%n)
      ts(1:h%n) = h%span_len(1:h%n)
      tsc(1:h%n) = h%score(1:h%n)
    end if
    call move_alloc(tl, h%left)
    call move_alloc(tr, h%right)
    call move_alloc(ts, h%span_len)
    call move_alloc(tsc, h%score)
    h%cap = new_cap
  end subroutine heap_grow

  subroutine heap_push(h, l, r, span_len, sc)
    type(spm_heap_t), intent(inout) :: h
    integer, intent(in) :: l, r, span_len
    real(real32), intent(in) :: sc
    integer :: idx, parent

    if (h%n >= h%cap) call heap_grow(h)
    h%n = h%n + 1
    idx = h%n
    h%left(idx) = l
    h%right(idx) = r
    h%span_len(idx) = span_len
    h%score(idx) = sc

    do while (idx > 1)
      parent = idx / 2
      if (.not. heap_higher(h%score(idx), h%left(idx), &
                            h%score(parent), h%left(parent))) exit
      call heap_swap(h, idx, parent)
      idx = parent
    end do
  end subroutine heap_push

  subroutine heap_pop(h, l, r, span_len)
    type(spm_heap_t), intent(inout) :: h
    integer, intent(out) :: l, r, span_len
    integer :: idx, c1, c2, best

    l = h%left(1)
    r = h%right(1)
    span_len = h%span_len(1)

    h%left(1) = h%left(h%n)
    h%right(1) = h%right(h%n)
    h%span_len(1) = h%span_len(h%n)
    h%score(1) = h%score(h%n)
    h%n = h%n - 1

    idx = 1
    do
      c1 = 2 * idx
      if (c1 > h%n) exit
      best = c1
      c2 = c1 + 1
      if (c2 <= h%n) then
        if (heap_higher(h%score(c2), h%left(c2), h%score(c1), h%left(c1))) then
          best = c2
        end if
      end if
      if (.not. heap_higher(h%score(best), h%left(best), &
                            h%score(idx), h%left(idx))) exit
      call heap_swap(h, idx, best)
      idx = best
    end do
  end subroutine heap_pop

  pure subroutine heap_swap(h, a, b)
    type(spm_heap_t), intent(inout) :: h
    integer, intent(in) :: a, b
    integer :: tl, tr, ts
    real(real32) :: tsc

    tl = h%left(a);     h%left(a) = h%left(b);         h%left(b) = tl
    tr = h%right(a);    h%right(a) = h%right(b);       h%right(b) = tr
    ts = h%span_len(a); h%span_len(a) = h%span_len(b); h%span_len(b) = ts
    tsc = h%score(a);   h%score(a) = h%score(b);       h%score(b) = tsc
  end subroutine heap_swap

  !> Wave 5 Byte-level BPE fragment encoder (llama-vocab.cpp:766-866):
  !> pre-tokenizes with hand-written scanner, encodes bytes via GPT-2 table,
  !> and applies rank-ordered merges via min-heap (rank ASC, left ASC).
  subroutine encode_bpe_fragment(tok, frag, out_buf, out_n, out_cap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: frag
    integer(int32), allocatable, intent(inout) :: out_buf(:)
    integer, intent(inout) :: out_n, out_cap
    integer, allocatable :: cstarts(:), clens(:)
    integer :: n_chunks, c, cs, ce
    character(len=:), allocatable :: bpe_word
    integer(int32) :: tid
    logical :: whole

    if (len(frag) == 0) return
    whole = ft_bpe_whole_words(tok%pre_name)
    call ft_bpe_pretokenize(frag, tok%pre_name, cstarts, clens, n_chunks)
    do c = 1, n_chunks
      cs = cstarts(c)
      ce = cs + clens(c) - 1
      bpe_word = ft_bpe_encode_bytes(frag(cs:ce))
      if (whole) then
        tid = ft_tokenizer_lookup(tok, bpe_word)
        if (tid >= 0_int32) then
          call append_id(out_buf, out_n, out_cap, tid)
          cycle
        end if
      end if
      call encode_bpe_word(tok, bpe_word, out_buf, out_n, out_cap)
    end do
    deallocate (cstarts, clens)
  end subroutine encode_bpe_fragment

  subroutine encode_bpe_word(tok, work, out_buf, out_n, out_cap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: work
    integer(int32), allocatable, intent(inout) :: out_buf(:)
    integer, intent(inout) :: out_n, out_cap
    integer, allocatable :: sym_start(:), sym_len(:), sym_prev(:), sym_next(:)
    integer :: n_work, n_sym, p, step, i, l, r, cand_sz, k
    integer(int32) :: tid, cand_rank
    type(bpe_heap_t) :: heap

    n_work = len(work)
    if (n_work == 0) return

    n_sym = 0
    p = 1
    do while (p <= n_work)
      step = int(ft_utf8_symbol_step(work, p))
      if (step <= 0) exit
      n_sym = n_sym + 1
      p = p + step
    end do

    allocate (sym_start(n_sym), sym_len(n_sym), sym_prev(n_sym), sym_next(n_sym))
    p = 1
    do i = 1, n_sym
      step = int(ft_utf8_symbol_step(work, p))
      sym_start(i) = p
      sym_len(i) = step
      sym_prev(i) = i - 1
      if (i < n_sym) then
        sym_next(i) = i + 1
      else
        sym_next(i) = 0
      end if
      p = p + step
    end do

    call bpe_heap_init(heap, max(16, n_sym))
    do i = 1, n_sym - 1
      call bpe_try_add_bigram(tok, work, sym_start, sym_len, i, i + 1, heap)
    end do

    do while (heap%n > 0)
      call bpe_heap_pop(heap, l, r, cand_sz, cand_rank)
      if (cand_rank < 0_int32) cycle
      if (sym_len(l) == 0 .or. sym_len(r) == 0) cycle
      if (sym_next(l) /= r) cycle
      if (sym_len(l) + sym_len(r) /= cand_sz) cycle

      sym_len(l) = sym_len(l) + sym_len(r)
      sym_len(r) = 0
      sym_next(l) = sym_next(r)
      if (sym_next(r) > 0) sym_prev(sym_next(r)) = l

      if (sym_prev(l) > 0) then
        call bpe_try_add_bigram(tok, work, sym_start, sym_len, sym_prev(l), l, heap)
      end if
      if (sym_next(l) > 0) then
        call bpe_try_add_bigram(tok, work, sym_start, sym_len, l, sym_next(l), heap)
      end if
    end do
    call bpe_heap_free(heap)

    i = 1
    do while (i > 0)
      if (sym_len(i) > 0) then
        tid = ft_tokenizer_lookup(tok, work(sym_start(i):sym_start(i) + sym_len(i) - 1))
        if (tid >= 0_int32) then
          call append_id(out_buf, out_n, out_cap, tid)
        else
          ! Fallback: emit individual UTF-8 BPE symbols
          k = sym_start(i)
          do while (k < sym_start(i) + sym_len(i))
            step = int(ft_utf8_symbol_step(work, k))
            if (step <= 0) exit
            tid = ft_tokenizer_lookup(tok, work(k:k + step - 1))
            if (tid >= 0_int32) then
              call append_id(out_buf, out_n, out_cap, tid)
            else
              call append_id(out_buf, out_n, out_cap, tok%unk_id)
            end if
            k = k + step
          end do
        end if
      end if
      i = sym_next(i)
    end do

    deallocate (sym_start, sym_len, sym_prev, sym_next)
  end subroutine encode_bpe_word

  subroutine bpe_try_add_bigram(tok, work, sym_start, sym_len, left_i, right_i, heap)
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=*), intent(in) :: work
    integer, intent(in) :: sym_start(:), sym_len(:), left_i, right_i
    type(bpe_heap_t), intent(inout) :: heap
    integer(int32) :: rnk

    if (sym_len(left_i) <= 0 .or. sym_len(right_i) <= 0) return
    rnk = ft_bpe_merges_rank(tok%merges, &
            work(sym_start(left_i):sym_start(left_i) + sym_len(left_i) - 1), &
            work(sym_start(right_i):sym_start(right_i) + sym_len(right_i) - 1))
    if (rnk >= 0_int32) then
      call bpe_heap_push(heap, left_i, right_i, sym_len(left_i) + sym_len(right_i), rnk)
    end if
  end subroutine bpe_try_add_bigram

  subroutine bpe_heap_init(h, init_cap)
    type(bpe_heap_t), intent(out) :: h
    integer, intent(in) :: init_cap
    integer :: c

    c = max(16, init_cap)
    h%n = 0
    h%cap = c
    allocate (h%left(c), h%right(c), h%span_len(c), h%rank(c))
  end subroutine bpe_heap_init

  subroutine bpe_heap_free(h)
    type(bpe_heap_t), intent(inout) :: h

    h%n = 0
    h%cap = 0
    if (allocated(h%left)) deallocate (h%left)
    if (allocated(h%right)) deallocate (h%right)
    if (allocated(h%span_len)) deallocate (h%span_len)
    if (allocated(h%rank)) deallocate (h%rank)
  end subroutine bpe_heap_free

  pure logical function bpe_heap_better(h, a, b)
    type(bpe_heap_t), intent(in) :: h
    integer, intent(in) :: a, b

    if (h%rank(a) < h%rank(b)) then
      bpe_heap_better = .true.
    else if (h%rank(a) > h%rank(b)) then
      bpe_heap_better = .false.
    else
      bpe_heap_better = (h%left(a) < h%left(b))
    end if
  end function bpe_heap_better

  subroutine bpe_heap_swap(h, a, b)
    type(bpe_heap_t), intent(inout) :: h
    integer, intent(in) :: a, b
    integer :: ti
    integer(int32) :: tr

    ti = h%left(a);     h%left(a)     = h%left(b);     h%left(b)     = ti
    ti = h%right(a);    h%right(a)    = h%right(b);    h%right(b)    = ti
    ti = h%span_len(a); h%span_len(a) = h%span_len(b); h%span_len(b) = ti
    tr = h%rank(a);     h%rank(a)     = h%rank(b);     h%rank(b)     = tr
  end subroutine bpe_heap_swap

  subroutine bpe_heap_push(h, left_i, right_i, span_sz, rnk)
    type(bpe_heap_t), intent(inout) :: h
    integer, intent(in) :: left_i, right_i, span_sz
    integer(int32), intent(in) :: rnk
    integer, allocatable :: tl(:), tr(:), ts(:)
    integer(int32), allocatable :: trk(:)
    integer :: new_cap, idx, parent

    if (h%n >= h%cap) then
      new_cap = h%cap * 2
      allocate (tl(new_cap), tr(new_cap), ts(new_cap), trk(new_cap))
      tl(1:h%n)  = h%left(1:h%n)
      tr(1:h%n)  = h%right(1:h%n)
      ts(1:h%n)  = h%span_len(1:h%n)
      trk(1:h%n) = h%rank(1:h%n)
      call move_alloc(tl, h%left)
      call move_alloc(tr, h%right)
      call move_alloc(ts, h%span_len)
      call move_alloc(trk, h%rank)
      h%cap = new_cap
    end if

    h%n = h%n + 1
    idx = h%n
    h%left(idx)     = left_i
    h%right(idx)    = right_i
    h%span_len(idx) = span_sz
    h%rank(idx)     = rnk

    do while (idx > 1)
      parent = idx / 2
      if (bpe_heap_better(h, idx, parent)) then
        call bpe_heap_swap(h, idx, parent)
        idx = parent
      else
        exit
      end if
    end do
  end subroutine bpe_heap_push

  subroutine bpe_heap_pop(h, left_i, right_i, span_sz, rnk)
    type(bpe_heap_t), intent(inout) :: h
    integer, intent(out) :: left_i, right_i, span_sz
    integer(int32), intent(out) :: rnk
    integer :: idx, lc, rc, best

    left_i  = h%left(1)
    right_i = h%right(1)
    span_sz = h%span_len(1)
    rnk     = h%rank(1)

    if (h%n == 1) then
      h%n = 0
      return
    end if

    h%left(1)     = h%left(h%n)
    h%right(1)    = h%right(h%n)
    h%span_len(1) = h%span_len(h%n)
    h%rank(1)     = h%rank(h%n)
    h%n = h%n - 1

    idx = 1
    do
      lc = 2 * idx
      rc = lc + 1
      best = idx
      if (lc <= h%n) then
        if (bpe_heap_better(h, lc, best)) best = lc
      end if
      if (rc <= h%n) then
        if (bpe_heap_better(h, rc, best)) best = rc
      end if
      if (best == idx) exit
      call bpe_heap_swap(h, idx, best)
      idx = best
    end do
  end subroutine bpe_heap_pop

end module ft_tokenizer
