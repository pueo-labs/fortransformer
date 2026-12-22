!> A file that asks for something this engine does not do must be refused, and
!> what it does ask for must change the result. Each check here once passed
!> silently with wrong numbers.
program test_model_rules
  use fortransformer
  use ft_bpe, only: ft_bpe_pretokenize, ft_bpe_split_rule, FT_SPLIT_UNKNOWN, FT_SPLIT_GPT2, FT_SPLIT_DIGIT, &
    FT_SPLIT_LLAMA3, FT_SPLIT_QWEN2, FT_SPLIT_MINICPM5, FT_SPLIT_DEFAULT
  use ft_unicode, only: ft_is_letter, ft_is_mark, ft_is_number, ft_is_punctuation, ft_is_space
  use ft_trace_lab, only: ft_trace_replay
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_bpe_gguf, ft_gen_synthetic_qwen2_gguf
  implicit none
  character(len=*), parameter :: path = "test_model_rules.tmp"
  integer(int32), parameter :: ids(*) = [1, 9, 4, 17, 30, 2, 11, 25, 8, 3, 19, 6]
  type(ft_status_t) :: st
  integer :: failed = 0

  call rope_table()
  call rope_file()
  call unknown_tensor()
  call unknown_scaling()
  call split_rules()
  call rule_names()
  call default_rule()
  call characters()
  call unknown_rule()
  call begin_and_end()
  call no_ids()
  call embeddings()
  call whole_words()
  call user_tokens()
  call wipe(path)
  if (failed > 0) error stop 1
  print '(a)', "model rule checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine slurp(name, bytes)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: bytes
    integer :: u, n
    open (newunit=u, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: bytes)
    read (u) bytes
    close (u)
  end subroutine slurp

  subroutine spill(name, bytes)
    character(len=*), intent(in) :: name, bytes
    integer :: u
    call wipe(name)
    open (newunit=u, file=name, access="stream", form="unformatted", status="replace", action="write")
    write (u) bytes
    close (u)
  end subroutine spill

  pure logical function same(a, b)
    real(real32), intent(in) :: a(:), b(:)
    same = size(a) == size(b)
    if (same) same = all(transfer(a, [0_int32]) == transfer(b, [0_int32]))
  end function same

  subroutine rope_table()
    real(real32) :: c1(8), s1(8), c2(8), s2(8), ones(8), twos(8), mixed(8)

    ones = 1.0_real32
    twos = 2.0_real32
    mixed = [1.0_real32, 1.0_real32, 1.0_real32, 1.0_real32, 1.0_real32, 4.0_real32, 32.0_real32, 32.0_real32]
    call ft_rope_table_ref(c1, s1, 40, 16, 10000.0_real32)
    call ft_rope_table_ref(c2, s2, 40, 16, 10000.0_real32, divisors=ones)
    call check(same(c1, c2) .and. same(s1, s2), "divisors of one change nothing")
    call ft_rope_table_ref(c2, s2, 40, 16, 10000.0_real32, divisors=mixed)
    call check(same(c1(:5), c2(:5)) .and. .not. same(s1(6:), s2(6:)), "each pair has its own divisor")
    call ft_rope_table_ref(c1, s1, 40, 16, 10000.0_real32)
    call ft_rope_table_ref(c2, s2, 80, 16, 10000.0_real32, divisors=twos)
    call check(same(c1, c2) .and. same(s1, s2), "half speed at twice the position")
    call ft_rope_table_yarn_ref(c1, s1, 40, 16, 10000.0_real32, 4.0_real32, 32)
    call ft_rope_table_yarn_ref(c2, s2, 80, 16, 10000.0_real32, 4.0_real32, 32, divisors=twos)
    call check(same(c1, c2) .and. same(s1, s2), "YaRN takes divisors")
  end subroutine rope_table

  !> Add a one-dimensional F32 tensor to a GGUF file.
  subroutine add_tensor(name, values)
    character(len=*), intent(in) :: name
    real(real32), intent(in) :: values(:)
    type(ft_gguf_info_t) :: info
    character(len=:), allocatable :: bytes, head, body, entry
    character(len=4) :: raw
    integer(int64) :: at, body_len
    integer :: i

    call ft_gguf_inspect(path, info, st)
    call check(ft_is_ok(st), "fixture before adding a tensor")
    call slurp(path, bytes)
    body = bytes(info%data_offset + 1:)
    call pad(body)
    body_len = len(body, int64)
    do i = 1, size(values)
      raw = transfer(values(i), raw)
      body = body // raw
    end do
    call pad(body)
    entry = i64(len(name, int64)) // name // i32(1) // i64(size(values, kind=int64)) // i32(0) // i64(body_len)
    at = info%header_end
    head = bytes(:at) // entry
    head(9:16) = i64(info%tensor_count + 1_int64)
    call pad(head)
    call spill(path, head // body)
  end subroutine add_tensor

  subroutine pad(text)
    character(len=:), allocatable, intent(inout) :: text
    text = text // repeat(achar(0), modulo(-len(text), 32))
  end subroutine pad

  pure function i64(v) result(b)
    integer(int64), intent(in) :: v
    character(len=8) :: b
    b = transfer(v, b)
  end function i64

  pure function i32(v) result(b)
    integer, intent(in) :: v
    character(len=4) :: b
    b = transfer(int(v, int32), b)
  end function i32

  !> Llama 3.1 and later store rope_freqs.weight. Halving every rotation must
  !> equal a linear scale of two in every bit, on each path.
  subroutine rope_file()
    type(ft_model_t), allocatable :: plain, slow
    real(real32), allocatable :: want(:, :), got(:, :), first(:, :), last(:)
    real(real32) :: twos(4)
    character(len=64) :: id
    integer :: mode

    allocate (plain, slow)
    twos = 2.0_real32
    call ft_gen_synthetic_llama_f32_gguf(path, 2, 32, 4, 2, 64, 32, .true., .true., st)
    call ft_model_load(path, plain, st)
    call check(ft_is_ok(st), "plain model loads")
    allocate (want(plain%hp%n_vocab, size(ids)), got(plain%hp%n_vocab, size(ids)), &
              first(plain%hp%n_vocab, size(ids)))
    call add_tensor("rope_freqs.weight", twos)
    call ft_model_load(path, slow, st)
    call check(ft_is_ok(st), "a model with rope_freqs loads")
    call check(allocated(slow%rope_freqs), "rope_freqs is kept")
    if (.not. ft_is_ok(st)) return
    id = repeat("a", 64)
    call check(ft_lora_state_id(plain, id) == id, "a plain model keeps its cache name")
    call check(ft_lora_state_id(slow, id) /= id, "state saved without rope_freqs is not reused")
    call logits_of(plain, want, 0)
    call logits_of(slow, got, 0)
    call check(.not. same(want(:, size(ids)), got(:, size(ids))), "rope_freqs changes the logits")
    plain%hp%rope_freq_scale = 0.5_real32
    do mode = 0, 3
      call logits_of(plain, want, mode)
      call logits_of(slow, got, mode)
      call check(all(transfer(want, [0_int32]) == transfer(got, [0_int32])), "rope_freqs of two is half speed")
    end do
    ! A divisor of four in every pair is not the same as a scale under YaRN,
    ! but leaving the divisors out would give the plain model's logits.
    plain%hp%rope_freq_scale = 1.0_real32
    plain%hp%yarn_scale = 4.0_real32
    plain%hp%yarn_orig_ctx = 16
    slow%hp%yarn_scale = 4.0_real32
    slow%hp%yarn_orig_ctx = 16
    call logits_of(slow, first, 0)
    do mode = 0, 3
      call logits_of(plain, want, mode)
      call logits_of(slow, got, mode)
      call check(maxval(abs(want(:, size(ids)) - got(:, size(ids)))) > 1.0e-3_real32, "YaRN takes the file's divisors")
      call check(maxval(abs(first - got)) < 1.0e-3_real32, "on every path")
    end do
    slow%hp%yarn_scale = 1.0_real32
    call logits_of(slow, got, 3)
    call ft_trace_replay(slow, ids, last, st)
    call check(ft_is_ok(st), "trace lab replays rope_freqs")
    if (ft_is_ok(st)) call check(maxval(abs(last - got(:, size(ids)))) < 1.0e-4_real32, "trace lab uses rope_freqs")
    call ft_model_free(slow)

    call ft_gen_synthetic_llama_f32_gguf(path, 1, 32, 4, 2, 64, 32, .true., .true., st)
    twos(3) = 0.0_real32
    call add_tensor("rope_freqs.weight", twos)
    call ft_model_load(path, slow, st)
    call check(st%code == FT_ERR_FORMAT, "a zero divisor is refused")
    call ft_gen_synthetic_llama_f32_gguf(path, 1, 32, 4, 2, 64, 32, .true., .true., st)
    twos(3) = 1.0e-40_real32
    call add_tensor("rope_freqs.weight", twos)
    call ft_model_load(path, slow, st)
    call check(st%code == FT_ERR_FORMAT, "a tiny divisor is refused")
  end subroutine rope_file

  !> Token by token on the reference and parallel paths, then both as batches.
  subroutine logits_of(model, out, mode)
    type(ft_model_t), intent(in) :: model
    real(real32), intent(out) :: out(:, :)
    integer, intent(in) :: mode
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer :: i

    out = 0.0_real32
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st)
    call ft_workspace_init(ws, model%hp, st, 32)
    if (mode < 2) then
      do i = 1, size(ids)
        call ft_forward_token_ref(model, kv, ws, ids(i), i - 1, st, use_par=mode == 1)
        out(:, i) = ws%logits
      end do
    else
      call ft_forward_batch_logits(model, kv, ws, ids, 0, out, st, use_par=mode == 3)
    end if
    call check(ft_is_ok(st), "forward pass")
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
  end subroutine logits_of

  !> Turn the unused general.name entry into a scaling type.
  subroutine unknown_scaling()
    type(ft_model_t), allocatable :: model
    character(len=:), allocatable :: old, new

    allocate (model)
    call ft_gen_synthetic_qwen2_gguf(path, 1, 32, 4, 2, 64, 32, .true., st)
    old = i64(12_int64) // "general.name" // i32(8) // i64(29_int64) // "fortransformer-mini-qwen2-f32"
    new = i64(23_int64) // "qwen2.rope.scaling.type" // i32(8) // i64(18_int64) // "longrope__________"
    call patch(old, new)
    call ft_model_load(path, model, st)
    call check(st%code == FT_ERR_UNSUPPORTED, "an unknown position scaling is refused")
  end subroutine unknown_scaling

  subroutine unknown_tensor()
    type(ft_model_t), allocatable :: model
    integer :: i
    character(len=27), parameter :: names(*) = [character(len=27) :: "blk.0.attn_sub_norm.weight", &
      "blk.1.attn_norm.weight", "blk.x.attn_norm.weight", "output_norm.bias", "rope_factors_long.weight", &
      "blk.0.attn_post_norm.weight", "blk.0.ffn_post_norm.weight", "blk.0.ffn_gate_inp.weight", &
      "blk.0.ffn_gate_exps.weight", "blk.00.attn_q.bias"]

    allocate (model)
    do i = 1, size(names)
      call ft_gen_synthetic_llama_f32_gguf(path, 1, 32, 4, 2, 64, 32, .true., .true., st)
      call add_tensor(trim(names(i)), [1.0_real32, 1.0_real32])
      call ft_model_load(path, model, st, header_only=.true.)
      call check(st%code == FT_ERR_UNSUPPORTED, "refused: " // trim(names(i)))
    end do
  end subroutine unknown_tensor

  !> Every name in the table, so that a misspelt one is noticed.
  subroutine rule_names()
    call names_have(FT_SPLIT_LLAMA3, "llama3 llama-v3 llama-bpe falcon3 falcon-h1 midm-2.0 jina-v5-nano lfm2 dbrx smaug-bpe")
    call names_have(FT_SPLIT_QWEN2, "qwen2 deepseek-r1-qwen kormo f2llmv2 domyn-edge megrez stablelm2 hunyuan solar-open grok-2")
    call names_have(FT_SPLIT_MINICPM5, "minicpm5")
    call names_have(FT_SPLIT_DIGIT, "smollm starcoder refact command-r codeshell exaone minerva-7b mellum2")
    call names_have(FT_SPLIT_GPT2, "gpt2 gpt-2 phi-2 gigachat a.x-4.0 mellum exaone4 mpt olmo jais trillion granite-docling")
    call names_have(FT_SPLIT_DEFAULT, "default")
    call names_have(FT_SPLIT_UNKNOWN, "tekken llama Qwen2 qwen2x")
  end subroutine rule_names

  subroutine names_have(rule, names)
    integer, intent(in) :: rule
    character(len=*), intent(in) :: names
    integer :: at, next

    at = 1
    do while (at <= len(names))
      next = index(names(at:) // " ", " ")
      call check(ft_bpe_split_rule(names(at:at + next - 2)) == rule, "rule of " // names(at:at + next - 2))
      at = at + next
    end do
  end subroutine names_have

  !> What llama.cpp does when a file names no rule: punctuation first, then
  !> GPT-2, then numbers, three digits at a time.
  subroutine default_rule()
    character(len=*), parameter :: half = char(194) // char(189) ! U+00BD, a number
    character(len=*), parameter :: quote = char(226) // char(128) // char(156) ! U+201C, punctuation

    call check(splits("don't in 12345", "default", "don|'|t| in| |123|45"), "default: contraction and digits")
    call check(splits("wait ... a+b", "default", "wait| |...| a|+|b"), "default: punctuation")
    call check(splits("x 1234567  y", "default", "x| |123|456|7| | y"), "default: groups of three")
    call check(splits("12" // half // "345", "default", "12" // half // "|345"), "default: other numbers")
    call check(splits(quote // "Hi" // char(255) // "9", "default", quote // "|Hi|" // char(255) // "|9"), &
               "default: beyond ASCII")
    call check(splits("a `b` c", "default", "a| `|b|`| c"), "default: a backquote is not cut out")
  end subroutine default_rule

  subroutine characters()
    integer(int32) :: cp
    integer :: classes

    call check(ft_is_letter(int(z'E9', int32)) .and. ft_is_letter(int(z'1EC7', int32)) .and. &
               ft_is_letter(int(z'BA4', int32)) .and. ft_is_letter(int(z'1E900', int32)), "letters")
    call check(.not. ft_is_letter(int(z'D7', int32)) .and. .not. ft_is_letter(-1_int32), "not letters")
    call check(ft_is_mark(int(z'301', int32)) .and. ft_is_mark(int(z'94D', int32)), "marks")
    call check(ft_is_number(int(z'BD', int32)) .and. ft_is_number(int(z'2167', int32)), "numbers")
    call check(ft_is_punctuation(int(z'201C', int32)) .and. .not. ft_is_punctuation(iachar("+", int32)), "punctuation")
    call check(ft_is_space(int(z'3000', int32)) .and. .not. ft_is_space(int(z'200B', int32)), "spaces")
    do cp = -1_int32, 1114111_int32
      classes = count([ft_is_letter(cp), ft_is_mark(cp), ft_is_number(cp), ft_is_punctuation(cp), ft_is_space(cp)])
      if (classes > 1) exit
    end do
    call check(cp > 1114111_int32, "no character is in two classes")
    call check(splits("ti" // char(225) // char(186) // char(191) // "ng Vi", "llama-bpe", &
                      "ti" // char(225) // char(186) // char(191) // "ng| Vi"), "Vietnamese words stay whole")
  end subroutine characters

  subroutine split_rules()
    character(len=*), parameter :: text = "It'S 12345 x  7" // achar(10) // achar(10) // "ok!"

    call check(splits(text, "llama-bpe", "It|'S| |123|45| x| | |7|" // achar(10) // achar(10) // "|ok|!"), "llama-bpe")
    call check(splits(text, "smaug-bpe", "It|'S| |123|45| x| | |7|" // achar(10) // achar(10) // "|ok|!"), "smaug-bpe")
    call check(splits(text, "dbrx", "It|'S| |123|45| x| | |7|" // achar(10) // achar(10) // "|ok|!"), "dbrx")
    call check(splits(text, "minicpm5", "It|'S| |123|45| x|  |7|" // achar(10) // achar(10) // "|ok|!"), "minicpm5")
    call check(splits(text, "qwen2", "It|'S| |1|2|3|4|5| x| | |7|" // achar(10) // achar(10) // "|ok|!"), "qwen2")
    call check(splits(text, "deepseek-r1-qwen", "It|'S| |1|2|3|4|5| x| | |7|" // achar(10) // achar(10) // "|ok|!"), &
               "deepseek-r1-qwen")
    call check(splits(text, "olmo", "It|'|S| 12345| x| | 7|" // achar(10) // "|" // achar(10) // "|ok|!"), "olmo")
  end subroutine split_rules

  logical function splits(text, rule, want)
    character(len=*), intent(in) :: text, rule, want
    integer, allocatable :: first(:), length(:)
    character(len=:), allocatable :: got
    integer :: n, i

    call ft_bpe_pretokenize(text, rule, first, length, n)
    got = ""
    do i = 1, n
      if (i > 1) got = got // "|"
      got = got // text(first(i):first(i) + length(i) - 1)
    end do
    splits = got == want .and. len(got) == len(want)
    if (.not. splits) print '(a,a,a,a)', "  ", rule, " gave ", got
  end function splits

  subroutine unknown_rule()
    type(ft_model_t), allocatable :: model

    allocate (model)
    call ft_gen_synthetic_qwen2_gguf(path, 1, 32, 4, 2, 64, 32, .true., st)
    call ft_model_load(path, model, st)
    call check(ft_is_ok(st), "a known rule loads")
    call patch(rule_entry("qwen2"), rule_entry("tekke"))
    call ft_model_load(path, model, st)
    call check(st%code == FT_ERR_UNSUPPORTED, "an unknown rule is refused")
  end subroutine unknown_rule

  pure function rule_entry(rule) result(bytes)
    character(len=*), intent(in) :: rule
    character(len=:), allocatable :: bytes
    bytes = "tokenizer.ggml.pre" // i32(8) // i64(len(rule, int64)) // rule
  end function rule_entry

  !> Replace the only copy of old in the file with new text of the same length.
  subroutine patch(old, new)
    character(len=*), intent(in) :: old, new
    character(len=:), allocatable :: bytes
    integer :: at

    call slurp(path, bytes)
    at = index(bytes, old)
    call check(at > 0 .and. len(old) == len(new), "patch point")
    if (at > 0) bytes(at:at + len(old) - 1) = new
    call spill(path, bytes)
  end subroutine patch

  subroutine load_tokenizer(tok)
    type(ft_tokenizer_t), intent(out) :: tok
    type(ft_gguf_info_t) :: info

    call ft_gguf_inspect(path, info, st)
    if (ft_is_ok(st)) call ft_tokenizer_load_gguf(info, tok, st)
    call check(ft_is_ok(st), "tokenizer loads")
  end subroutine load_tokenizer

  !> Llama 3 files often leave add_bos_token out and still expect the token.
  subroutine begin_and_end()
    type(ft_tokenizer_t) :: tok

    call ft_gen_synthetic_bpe_gguf(path, "llama-bpe", .true., st)
    call load_tokenizer(tok)
    call check(.not. tok%add_bos_default, "the file's own answer wins")
    call patch("add_bos_token", "add_xxx_token")
    call load_tokenizer(tok)
    call check(tok%add_bos_default .and. .not. tok%add_eos_default, "llama-bpe starts with the begin token")
    call ft_gen_synthetic_bpe_gguf(path, "smaug-bpe", .true., st)
    call patch("add_bos_token", "add_xxx_token")
    call load_tokenizer(tok)
    call check(.not. tok%add_bos_default, "smaug-bpe does not")
    call patch("add_xxx_token" // i32(7) // achar(0), "add_eos_token" // i32(7) // achar(1))
    call load_tokenizer(tok)
    call check(tok%add_eos_default, "add_eos_token is read")
  end subroutine begin_and_end

  !> Falcon 3 files name no begin token and expect number 11.
  subroutine no_ids()
    type(ft_tokenizer_t) :: tok

    call ft_gen_synthetic_bpe_gguf(path, "falcon3", .true., st)
    call patch("add_bos_token", "add_xxx_token")
    call patch("bos_token_id", "xxx_token_id")
    call patch("eos_token_id", "xxy_token_id")
    call load_tokenizer(tok)
    call check(tok%add_bos_default .and. tok%bos_id == 11_int32 .and. tok%eos_id == 11_int32, "default ids")
  end subroutine no_ids

  !> The file's own pooling and end token.
  subroutine embeddings()
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: want(:), got(:)
    integer(int32), allocatable :: plain(:), marked(:)
    character(len=:), allocatable :: bytes
    integer :: kind

    allocate (model)
    call ft_gen_synthetic_qwen2_gguf(path, 1, 32, 4, 2, 64, 32, .true., st)
    ! The unused name makes room for the pooling type and one filler entry.
    call patch(i64(12_int64) // "general.name" // i32(8) // i64(29_int64) // "fortransformer-mini-qwen2-f32", &
               i64(18_int64) // "qwen2.pooling_type" // i32(4) // i32(1) // &
               i64(14_int64) // "general.filler" // i32(0) // "x")
    call slurp(path, bytes)
    bytes(17:24) = i64(transfer(bytes(17:24), 0_int64) + 1_int64)
    call spill(path, bytes)
    call ft_model_load(path, model, st)
    call check(ft_is_ok(st) .and. model%hp%pooling == 1, "pooling_type is read")
    if (.not. ft_is_ok(st)) return
    call ft_embed_tokens(model%tok, "a", plain, st)
    model%tok%add_eos_default = .true.
    call ft_embed_tokens(model%tok, "a", marked, st)
    call check(size(marked) == size(plain) + 1 .and. marked(size(marked)) == model%tok%eos_id, "the end token is added")
    call ft_kv_cache_init(kv, 1, 2, 8, 32, st)
    call ft_workspace_init(ws, model%hp, st, 32)
    do kind = 0, 4
      model%hp%pooling = kind
      call ft_eval_embed(model, kv, ws, ids, got, st)
      if (kind == 2 .or. kind == 4) then
        call check(st%code == FT_ERR_UNSUPPORTED, "other pooling is refused")
        cycle
      end if
      call ft_eval_embed(model, kv, ws, ids, want, st, pool_mean=kind == 1)
      call check(ft_is_ok(st) .and. same(want, got), "the file's pooling is used")
    end do
  end subroutine embeddings

  !> "assistant" is a token that the fixture's merges cannot reach.
  subroutine whole_words()
    type(ft_tokenizer_t) :: tok
    integer(int32), allocatable :: got(:)

    call ft_gen_synthetic_bpe_gguf(path, "llama-bpe", .true., st)
    call load_tokenizer(tok)
    call ft_tokenizer_encode(tok, "assistant", .false., .false., got, st)
    call check(size(got) == 1, "llama-bpe takes a whole word")
    call ft_gen_synthetic_bpe_gguf(path, "smaug-bpe", .true., st)
    call load_tokenizer(tok)
    call ft_tokenizer_encode(tok, "assistant", .false., .false., got, st)
    call check(size(got) > 1, "smaug-bpe merges first")
  end subroutine whole_words

  !> Falcon 3 keeps line breaks and Qwen 3 its thinking marks as user-defined
  !> tokens, which text always contains. Text must not forge a control token.
  subroutine user_tokens()
    type(ft_tokenizer_t) :: tok
    integer(int32), allocatable :: got(:)
    character(len=:), allocatable :: bytes
    integer(int32) :: id
    integer :: at, kind

    do kind = 3, 4
      call ft_gen_synthetic_bpe_gguf(path, "smaug-bpe", .true., st)
      call load_tokenizer(tok)
      id = ft_tokenizer_lookup(tok, "assistant")
      call slurp(path, bytes)
      at = index(bytes, "tokenizer.ggml.token_type") + 25 + 16 + 4 * id
      bytes(at:at + 3) = i32(kind)
      call spill(path, bytes)
      call load_tokenizer(tok)
      call ft_tokenizer_encode(tok, "xassistantassistant y", .false., .false., got, st)
      call check((count(got == id) == 2 .and. got(2) == id) .eqv. kind == 4, "plain text finds user-defined tokens only")
      call ft_tokenizer_encode(tok, "xassistantassistant y", .false., .true., got, st)
      call check(count(got == id) == 2, "both kinds are found on request")
    end do
    ! The names that shape a chat stay control tokens, whatever the file says.
    do kind = 1, 4, 3
      call ft_gen_synthetic_bpe_gguf(path, "smaug-bpe", .true., st)
      call load_tokenizer(tok)
      id = ft_tokenizer_lookup(tok, "<|im_start|>")
      call slurp(path, bytes)
      at = index(bytes, "tokenizer.ggml.token_type") + 25 + 16 + 4 * id
      call check(id > 0 .and. bytes(at:at + 3) == i32(3), "the fixture has a control token")
      bytes(at:at + 3) = i32(kind)
      call spill(path, bytes)
      call load_tokenizer(tok)
      call ft_tokenizer_encode(tok, "a<|im_start|>b", .false., .false., got, st)
      call check(ft_is_ok(st) .and. count(got == id) == 0, "text cannot forge a chat token")
      call ft_tokenizer_encode(tok, "a<|im_start|>b", .false., .true., got, st)
      call check(count(got == id) == 1, "a chat token is found on request")
    end do
  end subroutine user_tokens
end program test_model_rules
