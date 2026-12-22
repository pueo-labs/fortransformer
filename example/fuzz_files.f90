! Damage every kind of file the engine reads, repeatably from a seed, and
! read it back. Each case must end in a result or an error status. A crash, a
! hang or a report from the sanitizers is a defect.
!
!   fuzz_files [SECONDS] [SEED] [CASE]
!
! SECONDS is the time to spend (20). The same SEED (1) gives the same cases, so
! a failure can be repeated: give the CASE it stopped at to run only that one.
program fuzz_files
  use, intrinsic :: iso_fortran_env, only: output_unit
  use fortransformer
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_Q8_0
  use ft_session_store, only: ft_pi_log_t, ft_pi_checkpoint, ft_pi_restore, ft_pi_labels
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_moe_gguf, &
    ft_gen_synthetic_qwen35_gguf, ft_gen_synthetic_qwen2_gguf, ft_gen_synthetic_spm_gguf, &
    ft_gen_adapter_gguf
  implicit none
  character(len=*), parameter :: path = "fuzz-case.tmp"
  character(len=64), parameter :: sha = repeat("a", 64)
  integer(int64), parameter :: MAX_WORK = 268435456_int64 ! bytes a case may ask for
  integer(int32), parameter :: ids(4) = [1, 5, 9, 2]

  type :: sample_t
    character(len=:), allocatable :: name, bytes
    integer :: head = 0 ! most changes land in the first bytes, where sizes are
    integer, allocatable :: fields(:) ! where the values and shapes of a GGUF start
    logical :: sealed = .false. ! bytes end in their own SHA-256, which is renewed
  end type sample_t

  type(sample_t) :: samples(12)
  type(ft_model_t), allocatable :: base
  type(ft_status_t) :: st
  type(ft_rng_t) :: rng
  integer :: seconds, seed, only, i, kind, accepted(size(samples)), tried(size(samples))
  integer(int64) :: t0, t1, rate
  character(len=:), allocatable :: bytes

  seconds = number(1, 20)
  seed = number(2, 1)
  only = number(3, 0)
  allocate (base)
  call make_samples()
  accepted = 0
  tried = 0
  do kind = 1, size(samples) ! undamaged, each must be read
    call try(kind, samples(kind)%bytes, .true.)
  end do
  accepted = 0

  call system_clock(t0, rate)
  i = max(1, only)
  do
    kind = mod(i - 1, size(samples)) + 1
    ! Each case has its own sequence, so that one can run alone.
    call ft_rng_seed(rng, int(seed, int64) * 1000003_int64 + int(i, int64))
    call damage(samples(kind), (i - 1) / size(samples), bytes)
    if (only > 0) print '(a,i0,2a)', "case ", i, " ", samples(kind)%name
    call try(kind, bytes, .false.)
    if (only > 0) exit
    call system_clock(t1)
    if (t1 - t0 >= int(seconds, int64) * rate) exit
    i = i + 1
    if (mod(i, 200) == 0) then ! a crash is then within the last 200 cases
      write (output_unit, '(a,i0)') "at case ", i
      flush (output_unit)
    end if
  end do
  call wipe(path)
  do kind = 1, size(samples)
    print '(a,a20,2(i8,a))', "  ", samples(kind)%name, tried(kind) - 1, " cases", accepted(kind), " still valid"
  end do
  print '(a,i0,a,i0)', "fuzz_files: ", i, " cases from seed ", seed

contains

  integer function number(position, default)
    integer, intent(in) :: position, default
    character(len=16) :: text
    integer :: ios

    number = default
    if (command_argument_count() < position) return
    call get_command_argument(position, text)
    read (text, *, iostat=ios) number
    if (ios /= 0 .or. number < 0) error stop "usage: fuzz_files [SECONDS] [SEED] [CASE]"
  end function number

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine slurp(name, text)
    character(len=*), intent(in) :: name
    character(len=:), allocatable, intent(out) :: text
    integer :: u, n
    open (newunit=u, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: text)
    read (u) text
    close (u)
  end subroutine slurp

  subroutine spill(name, text)
    character(len=*), intent(in) :: name, text
    integer :: u
    call wipe(name)
    open (newunit=u, file=name, access="stream", form="unformatted", status="replace", action="write")
    write (u) text
    close (u)
  end subroutine spill

  !> Keep the file just written as sample k.
  subroutine keep(k, name, head)
    integer, intent(in) :: k
    character(len=*), intent(in) :: name
    integer, intent(in), optional :: head
    type(ft_gguf_info_t) :: info
    integer :: i

    if (.not. ft_is_ok(st)) error stop "cannot make a sample: " // name // ": " // st%message
    call slurp(path, samples(k)%bytes)
    samples(k)%name = name
    samples(k)%head = len(samples(k)%bytes)
    if (present(head)) then
      samples(k)%head = head
    else
      call ft_gguf_inspect(path, info, st)
      if (ft_is_ok(st)) then
        samples(k)%head = int(info%data_offset)
        allocate (samples(k)%fields(size(info%kvs) + size(info%tensors)))
        do i = 1, size(info%kvs)
          samples(k)%fields(i) = after(samples(k)%bytes, info%kvs(i)%key)
        end do
        do i = 1, size(info%tensors)
          samples(k)%fields(size(info%kvs) + i) = after(samples(k)%bytes, info%tensors(i)%name)
        end do
      end if
    end if
    call wipe(path)
  end subroutine keep

  !> Where the four bytes after a name end: a type or a number of dimensions.
  integer function after(text, name)
    character(len=*), intent(in) :: text, name
    after = index(text, name) + len(name) + 4
  end function after

  subroutine make_samples()
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_receipt_t) :: receipt
    type(ft_session_tree_t) :: tree
    type(ft_pi_log_t) :: journal
    type(ft_sampler_params_t) :: sampler
    type(ft_rng_t) :: draw
    integer(int32), allocatable :: made(:)
    character(len=8) :: length
    character(len=64) :: digest
    character(len=*), parameter :: header = '{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"F32",' // &
      '"shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"I64","shape":[2],"data_offsets":[24,40]}}'
    integer :: node

    call wipe(path)
    call ft_gen_synthetic_moe_gguf(path, "olmoe", 1, 32, 1, 1, 32, 4, 2, 32, GGML_TYPE_F32, .true., st)
    call keep(12, "llama with experts")
    do ! both names have five letters
      node = index(samples(12)%bytes, "olmoe")
      if (node == 0) exit
      samples(12)%bytes(node:node + 4) = "llama"
    end do
    call ft_gen_synthetic_llama_f32_gguf(path, 1, 16, 2, 1, 32, 32, .true., .true., st)
    call ft_model_load(path, base, st)
    call keep(1, "llama")
    call ft_gen_synthetic_moe_gguf(path, "olmoe", 1, 32, 2, 1, 32, 4, 2, 32, GGML_TYPE_Q8_0, .true., st)
    call keep(2, "olmoe")
    call ft_gen_synthetic_qwen35_gguf(path, 2, 2, 4, 32, st)
    call keep(3, "qwen35")
    call ft_gen_synthetic_qwen2_gguf(path, 1, 16, 2, 1, 32, 32, .true., st)
    call keep(4, "qwen2")
    call ft_gen_synthetic_spm_gguf(path, .true., st)
    call keep(5, "tokenizer")
    call ft_gen_adapter_gguf(path, "adapter", "lora", "llama", 8.0, &
                             [character(len=32) :: "blk.0.attn_q.weight.lora_a", "blk.0.attn_q.weight.lora_b"], &
                             reshape([16, 2, 2, 16], [2, 2]), GGML_TYPE_F32, .true., st)
    call keep(6, "adapter")
    length = transfer(int(len(header), int64), length)
    call spill(path, length // header // repeat(achar(1), 40))
    st = ft_status_ok()
    call keep(7, "safetensors", 8 + len(header))

    call ft_model_cache_init(base, kv, 8, st)
    call ft_workspace_init(ws, base%hp, st, 8)
    call ft_prefill_ref(base, kv, ws, ids, st)
    call ft_kv_cache_save(path, kv, sha, ids, st)
    call keep(8, "saved prompt", 200)
    sampler = ft_sampler_default()
    call ft_receipt_begin(receipt, sha, ids, 3, 1_int64, sampler, FT_KV_F32, .false., .false., .false., st)
    call ft_rng_seed(draw, receipt%seed)
    call ft_generate_sampled_ref(base, kv, ws, ids, 3, sampler, draw, made, st, receipt=receipt)
    call ft_receipt_write(path, receipt, st)
    call keep(9, "receipt", 0)
    samples(9)%head = len(samples(9)%bytes)
    call new_session(tree, journal)
    call ft_tree_append(tree, "user", "question", node)
    call ft_tree_append(tree, "assistant", "answer", node)
    associate (r => journal%receipts(2))
      r%outcome = "unverified"
      r%excerpts = "[D1:L1] private passage" // achar(10) // "[G1] graph fact"
      r%labels = ft_pi_labels(r%excerpts)
      call ft_sha256_string(r%excerpts, digest)
      r%digest = digest
      r%observations = "calc: 42"
      r%review = "team/source_check: REVISE"
      r%generated = 81
      r%prompts = 240
      r%tools = 1
    end associate
    call ft_pi_checkpoint(path, tree, journal, .true., st)
    call keep(10, "session", 0)
    samples(10)%bytes = samples(10)%bytes(:len(samples(10)%bytes) - 64)
    samples(10)%head = len(samples(10)%bytes)
    samples(10)%sealed = .true.
    samples(11)%name = "request and schema"
    samples(11)%bytes = '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"calc",' // &
      '"arguments":{"expression":"(1+2)*sqrt(16)"}}}' // achar(10) // &
      '{"type":"object","properties":{"run":{"type":"integer","minimum":1,"maximum":99},' // &
      '"state":{"type":"string","enum":["on","off"]},' // &
      '"v":{"type":"array","maxItems":3,"items":{"type":"number"}}},"required":["run","state"],"additionalProperties":false}'
    samples(11)%head = len(samples(11)%bytes)
  end subroutine make_samples

  subroutine new_session(tree, journal)
    type(ft_session_tree_t), intent(out) :: tree
    type(ft_pi_log_t), intent(out) :: journal
    call ft_tree_init(tree)
    journal%model = "sample"
    journal%ctx = 64
    journal%step_tokens = 8
  end subroutine new_session

  integer function draw_below(n)
    integer, intent(in) :: n
    integer(int64) :: word
    call ft_rng_next_u32(rng, word)
    draw_below = int(modulo(word, int(max(1, n), int64)))
  end function draw_below

  !> First every value and shape of a GGUF becomes each odd number in turn. Then
  !> one to six random changes: bits, bytes, sizes with extreme values, cuts and copies.
  subroutine damage(sample, turn, text)
    type(sample_t), intent(in) :: sample
    integer, intent(in) :: turn
    character(len=:), allocatable, intent(out) :: text
    integer(int64), parameter :: odd(*) = [7_int64, 65536_int64, 0_int64, 1_int64, -1_int64, 2147483647_int64, 2147483648_int64, &
      4294967295_int64, 4294967296_int64, 4611686018427387904_int64, 9223372036854775807_int64]
    character(len=8) :: word
    integer :: k, at, n, from

    text = sample%bytes
    if (allocated(sample%fields)) then ! token tables would take most random hits
      if (turn < size(sample%fields) * size(odd)) then
        at = sample%fields(1 + mod(turn, size(sample%fields)))
        word = transfer(odd(1 + turn / size(sample%fields)), word)
        text(at:at + 3) = word(:4)
        return
      end if
    end if
    do k = 0, draw_below(6)
      if (len(text) < 32) return
      n = min(sample%head, len(text))
      if (draw_below(8) == 0) n = len(text)
      at = 1 + draw_below(n)
      select case (draw_below(6))
      case (0)
        text(at:at) = achar(ieor(iachar(text(at:at)), ishft(1, draw_below(7))))
      case (1)
        text(at:at) = char(draw_below(256))
      case (2, 3) ! sizes and counts are little-endian, of 4 or 8 bytes
        at = min(at, len(text) - 7)
        word = transfer(odd(1 + draw_below(size(odd))), word)
        n = merge(3, 7, draw_below(2) == 0)
        text(at:at + n) = word(:n + 1)
      case (4)
        n = 1 + draw_below(min(40, len(text) / 2))
        from = 1 + draw_below(len(text) - n)
        at = min(at, len(text) - n)
        text(at:at + n - 1) = text(from:from + n - 1)
      case (5)
        if (draw_below(2) == 0) then
          text = text(:len(text) - draw_below(len(text) / 2))
        else ! or lose a few bytes in the middle
          n = min(1 + draw_below(16), len(text) - at)
          text = text(:at - 1) // text(at + n:)
        end if
      end select
    end do
  end subroutine damage

  !> Read one case with whatever reads that kind of file.
  subroutine try(k, text, must)
    integer, intent(in) :: k
    character(len=*), intent(in) :: text
    logical, intent(in) :: must
    type(ft_kv_cache_t) :: kv
    type(ft_receipt_t) :: receipt
    type(ft_session_tree_t), allocatable :: tree
    type(ft_pi_log_t), allocatable :: journal
    type(ft_gguf_info_t) :: info
    type(ft_tokenizer_t) :: tok
    integer(int32), allocatable :: made(:)
    character(len=:), allocatable :: back
    character(len=64) :: seal
    logical :: ok

    tried(k) = tried(k) + 1
    seal = ""
    if (samples(k)%sealed) call ft_sha256_string(text, seal)
    if (k /= 11) call spill(path, text // trim(seal))
    select case (k)
    case (1:4, 12)
      call try_model(ok)
    case (5)
      call ft_gguf_inspect(path, info, st)
      if (ft_is_ok(st)) call ft_tokenizer_load_gguf(info, tok, st)
      ok = ft_is_ok(st)
      if (ok) then
        call ft_tokenizer_encode(tok, "The h" // char(195) // char(169) // " 12 <s>", .true., .true., made, st)
        if (ft_is_ok(st)) call ft_tokenizer_detokenize(tok, made, back, st)
      end if
    case (6)
      call ft_lora_load(base, path, 1.0, st)
      ok = ft_is_ok(st)
      call ft_lora_free(base)
    case (7)
      call try_safetensors(ok)
    case (8)
      call ft_model_cache_init(base, kv, 8, st)
      call ft_kv_cache_load(path, kv, sha, made, st)
      ok = ft_is_ok(st)
    case (9)
      call ft_receipt_read(path, receipt, st)
      ok = ft_is_ok(st)
    case (10)
      allocate (tree, journal)
      call new_session(tree, journal)
      call ft_pi_restore(path, tree, journal, st)
      ok = ft_is_ok(st)
    case default
      call try_text(text, ok)
    end select
    if (ok) accepted(k) = accepted(k) + 1
    if (must .and. .not. ok) then
      print '(4a)', "sample ", samples(k)%name, ": ", st%message
      error stop "an undamaged sample was refused"
    end if
  end subroutine try

  subroutine try_model(ok)
    logical, intent(out) :: ok
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer(int32), allocatable :: prompt(:)
    integer :: ctx

    allocate (model)
    call ft_model_load(path, model, st)
    ok = ft_is_ok(st)
    if (.not. ok) return
    ctx = min(8, model%hp%n_ctx)
    if (ft_workspace_bytes(model%hp, ctx) + ft_model_cache_bytes(model%hp, ctx, FT_KV_F32) > MAX_WORK) return
    call ft_model_cache_init(model, kv, ctx, st)
    if (ft_is_ok(st)) call ft_workspace_init(ws, model%hp, st, ctx)
    if (.not. ft_is_ok(st)) return
    prompt = min(ids(:min(4, ctx)), int(model%hp%n_vocab - 1, int32))
    call ft_prefill_ref(model, kv, ws, prompt, st, use_par=.true.)
    call ft_tokenizer_encode(model%tok, "a b<s>1", .true., .true., prompt, st)
  end subroutine try_model

  subroutine try_safetensors(ok)
    logical, intent(out) :: ok
    type(ft_st_info_t) :: info
    integer(int8), allocatable :: raw(:)
    integer(int64) :: t

    call ft_safetensors_inspect(path, info, st)
    ok = ft_is_ok(st)
    if (.not. ok) return
    do t = 1, size(info%tensors, kind=int64)
      call ft_safetensors_read_tensor_bytes(info, t, raw, st)
    end do
    st = ft_status_ok()
  end subroutine try_safetensors

  subroutine try_text(text, ok)
    character(len=*), intent(in) :: text
    logical, intent(out) :: ok
    type(ft_mcp_server_t) :: server
    type(ft_schema_t) :: schema
    character(len=:), allocatable :: reply
    logical :: has_reply
    integer :: at

    at = index(text, achar(10))
    if (at == 0) at = len(text) / 2
    call ft_mcp_handle_line(server, text(:at - 1), reply, has_reply)
    call ft_a2a_handle_line(text(:at - 1), reply, .false., .false.)
    call ft_schema_compile(text(at + 1:), schema, st)
    ok = ft_is_ok(st)
  end subroutine try_text
end program fuzz_files
