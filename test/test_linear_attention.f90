!> Models whose layers mostly keep a fixed recurrent state. Every path must give
!> the same numbers, going back must never leave a wrong state behind, and
!> what cannot be done with such a state must be refused.
program test_linear_attention
  use fortransformer
  use ft_bpe, only: ft_bpe_pretokenize
  use ft_unicode, only: ft_is_letter, ft_is_mark, ft_is_number, ft_is_space
  use ft_deltanet, only: ft_deltanet_chunk_dc
  use ft_fixture_gen, only: ft_gen_synthetic_qwen35_gguf, ft_gen_synthetic_qwen2_gguf
  implicit none
  character(len=*), parameter :: path = "test_linear_attention.tmp"
  character(len=*), parameter :: saved = "test_linear_attention_kv.tmp"
  integer, parameter :: N_IDS = 150
  type(ft_status_t) :: st
  integer(int32) :: ids(N_IDS)
  integer :: failed = 0, i

  ids = [(int(modulo(37 * i + i * i * 3, 280), int32), i=1, N_IDS)]
  call chunk_bits()
  call paths_agree(33)
  call paths_agree(32)
  call going_back()
  call saved_state()
  call refusals()
  call bad_files()
  call later_layers()
  call sizes()
  call thinking()
  call characters()
  call wipe()
  if (failed > 0) error stop 1
  print '(a)', "linear attention checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe()
    call drop(path)
    call drop(saved)
  end subroutine wipe

  subroutine drop(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine drop

  pure logical function same(a, b)
    real(real32), intent(in) :: a(:), b(:)
    same = size(a) == size(b)
    if (same) same = all(transfer(a, [0_int32]) == transfer(b, [0_int32]))
  end function same

  subroutine load(model, ok)
    type(ft_model_t), intent(out) :: model
    logical, intent(out) :: ok
    call ft_model_load(path, model, st)
    ok = ft_is_ok(st)
    if (.not. ok) print '(a)', st%message
  end subroutine load

  subroutine start(model, kv, ws, n_ctx)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(out) :: kv
    type(ft_workspace_t), intent(out) :: ws
    integer, intent(in) :: n_ctx
    call ft_model_cache_init(model, kv, n_ctx, st)
    call check(ft_is_ok(st), "cache")
    call ft_workspace_init(ws, model%hp, st, n_ctx)
    call check(ft_is_ok(st), "workspace")
  end subroutine start

  !> The parallel kernel against the plain one, below, at and past its width.
  subroutine chunk_bits()
    integer, parameter :: dims(*) = [1, 7, 31, 32, 33, 65]
    integer, parameter :: heads = 3, tokens = 5
    real(real32), allocatable :: q(:, :), k(:, :), v(:, :), a(:, :), b(:, :), s1(:, :, :), s2(:, :, :), y1(:, :), y2(:, :)
    integer :: m, d

    do m = 1, size(dims)
      d = dims(m)
      allocate (q(d * heads, tokens), k(d * heads, tokens), v(d * heads, tokens), a(heads, tokens), b(heads, tokens))
      allocate (s1(d, d, heads), y1(d * heads, tokens), y2(d * heads, tokens))
      call random_number(q)
      call random_number(k)
      call random_number(v)
      call random_number(a)
      call random_number(b)
      call random_number(s1)
      q = q - 0.5_real32
      k = k - 0.5_real32
      s2 = s1
      call ft_deltanet_chunk_ref(y1, s1, q, k, v, a, b, tokens, heads, d, d)
      call ft_deltanet_chunk_dc(y2, s2, q, k, v, a, b, tokens, heads, d, d)
      call check(all(transfer(y1, [0_int32]) == transfer(y2, [0_int32])), "chunk output bits")
      call check(all(transfer(s1, [0_int32]) == transfer(s2, [0_int32])), "chunk state bits")
      deallocate (q, k, v, a, b, s1, s2, y1, y2)
    end do
  end subroutine chunk_bits

  !> The reference path gives the values. The fast paths stay near it and equal
  !> one another in every bit, one token at a time or in batches.
  subroutine paths_agree(d)
    integer, intent(in) :: d
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: want(:, :), one(:, :), got(:, :)
    logical :: ok
    integer :: mode, n

    call ft_gen_synthetic_qwen35_gguf(path, 5, 4, d, 160, st)
    call load(model, ok)
    call check(ok, "the model loads")
    if (.not. ok) return
    call check(model%hp%n_recurrent == 4, "four of five layers are linear")
    n = model%hp%n_vocab
    allocate (want(n, N_IDS), one(n, N_IDS), got(n, N_IDS))
    call start(model, kv, ws, 160)
    call one_by_one(model, kv, ws, want, .false., .false., .false.)
    call one_by_one(model, kv, ws, got, .false., .false., .false.)
    call check(all(transfer(want, [0_int32]) == transfer(got, [0_int32])), "position 0 starts afresh")
    call one_by_one(model, kv, ws, one, .true., .false., .false.)
    call check(maxval(abs(one - want)) < 2.0e-3_real32, "the fast path is near the reference")
    call one_by_one(model, kv, ws, got, .false., .true., .false.)
    call check(all(transfer(one, [0_int32]) == transfer(got, [0_int32])), "parallel tokens")
    do mode = 1, 2
      call ft_forward_batch_logits(model, kv, ws, ids, 0, got, st, use_opt=mode == 1, use_par=mode == 2)
      call check(ft_is_ok(st), "batch")
      call check(all(transfer(one, [0_int32]) == transfer(got, [0_int32])), "batches equal single tokens")
    end do
    call ft_prefill_ref(model, kv, ws, ids(:90), st, use_par=.true.)
    call check(ft_is_ok(st) .and. same(ws%logits(:n), one(:, 90)), "prefill")
    call ft_prefill_ref(model, kv, ws, ids(91:), st, use_par=.true., start_pos0=90)
    call check(ft_is_ok(st) .and. same(ws%logits(:n), one(:, N_IDS)), "prefill in two parts")
    call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true., tile_size=7)
    call check(ft_is_ok(st) .and. same(ws%logits(:n), one(:, N_IDS)), "prefill in tiles of seven")
    call one_by_one(model, kv, ws, one, .false., .true., .true.)
    call ft_forward_batch_logits(model, kv, ws, ids, 0, got, st, use_par=.true., deterministic=.true.)
    call check(all(transfer(one, [0_int32]) == transfer(got, [0_int32])), "deterministic batches")
    call check(maxval(abs(one - want)) < 2.0e-3_real32, "deterministic is near the reference")
  end subroutine paths_agree

  subroutine one_by_one(model, kv, ws, out, opt, par, det)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    real(real32), intent(out) :: out(:, :)
    logical, intent(in) :: opt, par, det
    integer :: t
    out = 0.0_real32
    do t = 1, N_IDS
      call ft_forward_token_ref(model, kv, ws, ids(t), t - 1, st, use_opt=opt, use_par=par, deterministic=det)
      if (.not. ft_is_ok(st)) exit
      out(:, t) = ws%logits(:model%hp%n_vocab)
    end do
    call check(ft_is_ok(st), "single tokens")
  end subroutine one_by_one

  !> After any rewind, the tokens from the returned count on must give the same
  !> logits as a fresh start.
  subroutine going_back()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: want(:)
    integer :: back, kept, prompt
    logical :: ok, par

    call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 160, st)
    call load(model, ok)
    if (.not. ok) return
    call start(model, kv, ws, 160)
    do prompt = 20, 100, 80
      do back = 0, prompt, 9
        par = mod(back, 2) == 0
        call ft_prefill_ref(model, kv, ws, ids(:prompt), st, use_par=par)
        want = ws%logits
        call ft_kv_cache_rewind(kv, back, kept)
        call check(kept <= back .and. kv%n_used == kept .and. kv%n_seen == kept, "a rewind is never past the request")
        call ft_prefill_ref(model, kv, ws, ids(kept + 1:prompt), st, use_par=par, start_pos0=kept)
        call check(ft_is_ok(st) .and. same(want, ws%logits), "a rewind leaves the right state")
      end do
      call ft_prefill_ref(model, kv, ws, ids(:prompt), st, use_par=.true.)
      call ft_kv_cache_rewind(kv, prompt - 1, kept)
      call check(kept > 0 .or. prompt == 20, "the end of a long prompt can be reused")
    end do

    call ft_prefill_ref(model, kv, ws, ids(:20), st)
    call ft_forward_token_ref(model, kv, ws, ids(5), 5, st)
    call check(st%code == FT_ERR_INVALID_ARG, "an earlier position is refused")
    call ft_prefill_ref(model, kv, ws, ids(:20), st, use_par=.true., start_pos0=6)
    call check(st%code == FT_ERR_INVALID_ARG, "and as a batch")
    call ft_forward_token_ref(model, kv, ws, ids(21), 20, st)
    call check(ft_is_ok(st), "a refusal leaves the state as it was")
    call ft_kv_cache_mark(kv)
    call ft_forward_token_ref(model, kv, ws, ids(22), 21, st)
    call ft_kv_cache_rewind(kv, 21, kept)
    call check(kept == 21, "a mark can be returned to")
  end subroutine going_back

  !> A run that stops, is saved and resumes in a new cache must give the same
  !> bits as one that never stopped, for every way to keep K and V.
  subroutine saved_state()
    integer(int32), parameter :: kinds(3) = [FT_KV_F32, FT_KV_F16, FT_KV_Q8_0]
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv, back
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: want(:), goal(:)
    integer(int32), allocatable :: read_ids(:)
    character(len=64) :: id, key
    character(len=:), allocatable :: whole, text
    integer :: m, stop_at, kept, marked, cut, matched
    logical :: ok

    id = repeat("a", 64)
    call ft_gen_synthetic_qwen35_gguf(path, 5, 4, 8, 160, st)
    call load(model, ok)
    if (.not. ok) return
    call start(model, kv, ws, 160)
    do m = 1, size(kinds)
      call ft_model_cache_init(model, kv, 160, st, kv_type=kinds(m))
      call ft_model_cache_init(model, back, 150, st, kv_type=kinds(m))
      call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true.)
      want = ws%logits
      do stop_at = 1, 100, 33
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, ids(:stop_at), st, use_par=.true.)
        marked = kv%n_marked
        call ft_kv_cache_save(saved, kv, id, ids(:stop_at), st, replace=.true.)
        call check(ft_is_ok(st), "the state is saved: " // st%message)
        call ft_kv_cache_load(saved, back, id, read_ids, st)
        call check(ft_is_ok(st), "the state is loaded: " // st%message)
        if (.not. ft_is_ok(st)) return
        call check(back%n_used == stop_at .and. back%n_seen == stop_at .and. all(read_ids == ids(:stop_at)), &
                   "the position is kept")
        call check(back%n_marked == marked, "the mark is kept")
        call ft_prefill_ref(model, back, ws, ids(stop_at + 1:), st, use_par=.true., start_pos0=stop_at)
        call check(ft_is_ok(st) .and. same(want, ws%logits), "a resumed run equals an uninterrupted one")
        call ft_kv_cache_load(saved, back, id, read_ids, st)
        call ft_kv_cache_rewind(back, stop_at - 1, kept)
        call check(kept == max(0, marked), "a loaded state goes back to its mark")
        call ft_prefill_ref(model, back, ws, ids(kept + 1:), st, use_par=.true., start_pos0=kept)
        call check(ft_is_ok(st) .and. same(want, ws%logits), "and gives the same values from there")
      end do
    end do

    ! After a prompt and an answer, the shared entry ends at the mark.
    call ft_model_cache_init(model, kv, 160, st)
    call ft_model_cache_init(model, back, 160, st)
    call ft_prefill_ref(model, kv, ws, ids(:80), st, use_par=.true.)
    goal = ws%logits
    marked = kv%n_marked
    call check(marked > 0 .and. marked < 79, "a long prompt leaves a mark")
    call ft_forward_token_ref(model, kv, ws, 3_int32, 80, st, use_par=.true.)
    call ft_kv_radix_key(id, kv%kv_type, ids, marked, key)
    call drop(key(:32) // ".ftkv")
    do m = 1, 2
      call ft_kv_radix_save(".", kv, id, ids(:80), 79, st)
      call check(ft_is_ok(st), "a shared entry: " // st%message)
      call ft_kv_radix_load_longest(".", back, id, ids(:79), matched, st)
      call check(ft_is_ok(st) .and. matched == marked, "a shared entry is found")
      call ft_prefill_ref(model, back, ws, ids(matched + 1:80), st, use_par=.true., start_pos0=matched)
      call check(ft_is_ok(st) .and. same(goal, ws%logits), "a shared entry gives the same values")
      ! A damaged entry is replaced.
      if (m == 1) call put(key(:32) // ".ftkv", "FTKV0002")
    end do
    call drop(key(:32) // ".ftkv")
    call ft_prefill_ref(model, kv, ws, ids(:5), st)
    call ft_forward_token_ref(model, kv, ws, 3_int32, 5, st)
    call ft_kv_radix_save(".", kv, id, ids(:5), 4, st)
    call check(ft_is_ok(st), "a short prompt has nothing to save")

    ! Damaged files.
    call ft_prefill_ref(model, kv, ws, ids(:12), st)
    call ft_kv_cache_save(saved, kv, id, ids(:12), st, replace=.true.)
    call check(ft_is_ok(st) .and. kv%n_marked == 4, "a file with a mark")
    whole = get(saved)
    kept = len(whole) - 4 * 2 * state_size(kv) - 24
    do cut = 0, len(whole) - 1, 97
      call broken(back, id, whole(:cut), "a cut file")
    end do
    call broken(back, id, whole(:kept), "no state at all")
    call broken(back, id, whole // " ", "a longer file")
    do m = 0, 5
      text = whole
      text(kept + 4 * m + 1:kept + 4 * m + 4) = transfer(7_int32, "aaaa")
      if (m == 5) text(kept + 4 * m + 1:kept + 4 * m + 4) = transfer(12_int32, "aaaa")
      call broken(back, id, text, "another layout")
    end do
    text = whole
    text(kept + 25:kept + 28) = transfer(2139095040_int32, "aaaa")
    call broken(back, id, text, "an infinite value")
    text = whole
    text(len(text) - 3:) = transfer(2139095040_int32, "aaaa")
    call broken(back, id, text, "an infinite value at the mark")
    text = whole
    text(8:8) = "1"
    call broken(back, id, text, "the older version")
    call put(saved, whole)
    call ft_kv_cache_load(saved, back, id, read_ids, st)
    call check(ft_is_ok(st), "the undamaged file loads")
  end subroutine saved_state

  subroutine broken(back, id, bytes, what)
    type(ft_kv_cache_t), intent(inout) :: back
    character(len=*), intent(in) :: id, bytes, what
    integer(int32), allocatable :: read_ids(:)
    call put(saved, bytes)
    call ft_kv_cache_load(saved, back, id, read_ids, st)
    call check(.not. ft_is_ok(st), "refused: " // what)
  end subroutine broken

  pure integer function state_size(kv) result(n)
    type(ft_kv_cache_t), intent(in) :: kv
    integer :: l
    n = 0
    do l = 1, size(kv%recurrent)
      n = n + size(kv%recurrent(l)%s) + size(kv%recurrent(l)%hist)
    end do
  end function state_size

  subroutine put(name, bytes)
    character(len=*), intent(in) :: name, bytes
    integer :: u
    open (newunit=u, file=name, access="stream", form="unformatted", status="replace", action="write")
    write (u) bytes
    close (u)
  end subroutine put

  function get(name) result(bytes)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: bytes
    integer :: u, n
    open (newunit=u, file=name, access="stream", form="unformatted", status="old", action="read")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: bytes)
    read (u) bytes
    close (u)
  end function get

  subroutine refusals()
    type(ft_model_t) :: model, plain
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    character(len=64) :: id
    real(real32) :: few(1)
    logical :: ok

    call ft_gen_synthetic_qwen35_gguf(path, 2, 2, 8, 64, st)
    call load(model, ok)
    if (.not. ok) return
    call start(model, kv, ws, 64)
    id = repeat("a", 64)
    call ft_prefill_ref(model, kv, ws, ids(:9), st)
    call ft_kv_cache_save(saved, kv, id, ids(:9), st, n_used_override=5)
    call check(st%code == FT_ERR_INVALID_ARG, "a position whose state is gone cannot be saved")
    call ft_forward_token_ref(model, kv, ws, ids(10), 9, st, capture_q_layer=2, q_capture=few)
    call check(st%code == FT_ERR_INVALID_ARG, "a small buffer is refused")
    call ft_forward_token_ref(model, kv, ws, ids(10), 9, st)
    call check(ft_is_ok(st), "and the state can still be used")
    call ft_kv_cache_init(kv, 2, 1, 8, 64, st)
    call ft_forward_token_ref(model, kv, ws, ids(1), 0, st)
    call check(st%code == FT_ERR_INVALID_ARG, "a plain cache is refused")
    call ft_gen_synthetic_qwen2_gguf(path, 1, 16, 2, 1, 32, 64, .true., st)
    call load(plain, ok)
    if (.not. ok) return
    call ft_model_cache_init(model, kv, 64, st)
    call ft_workspace_init(ws, plain%hp, st, 64)
    call ft_forward_token_ref(plain, kv, ws, ids(1), 0, st)
    call check(st%code == FT_ERR_INVALID_ARG, "a plain model refuses a recurrent cache")
  end subroutine refusals

  !> Change one number in the file and expect a refusal.
  subroutine bad_files()
    character(len=*), parameter :: keys(*) = [character(len=30) :: "qwen35.full_attention_interval", &
      "qwen35.full_attention_interval", "qwen35.ssm.state_size", "qwen35.ssm.inner_size", "qwen35.ssm.group_count", &
      "qwen35.ssm.time_step_rank", "qwen35.ssm.conv_kernel", "qwen35.nextn_predict_layers", "qwen35.ssm.conv_kernel"]
    integer, parameter :: values(*) = [2, 9, 9, 33, 3, 0, 5, 4, 1000]
    integer :: m

    do m = 1, size(keys)
      call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 64, st)
      call patch(trim(keys(m)) // i32(4), i32(values(m)))
      call refused(trim(keys(m)))
    end do

    call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 64, st)
    call patch("blk.0.", "attn_q.weight", "ffn_up.weight")
    call refused("a layer of both kinds")
    if (.not. ft_is_ok(st)) call check(index(st%message, "both full and linear") > 0, "and says so")
  end subroutine bad_files

  subroutine refused(what)
    character(len=*), intent(in) :: what
    type(ft_model_t), allocatable :: model

    allocate (model)
    call ft_model_load(path, model, st)
    call check(.not. ft_is_ok(st), "refused: " // what)
  end subroutine refused

  pure function i32(v) result(b)
    integer, intent(in) :: v
    character(len=4) :: b
    b = transfer(int(v, int32), b)
  end function i32

  !> Overwrite what follows the first copy of mark.
  !> With old, the copy of mark that old follows, and new replaces old.
  subroutine patch(mark, new, old)
    character(len=*), intent(in) :: mark, new
    character(len=*), intent(in), optional :: old
    character(len=:), allocatable :: bytes
    integer :: u, n, at

    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="readwrite")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: bytes)
    read (u) bytes
    at = index(bytes, mark)
    if (present(old)) at = index(bytes, mark // old)
    call check(at > 0, "patch point")
    if (at > 0) write (u, pos=at + len(mark)) new
    close (u)
  end subroutine patch

  !> Layers that predict later tokens are in the file but not in the main pass.
  subroutine later_layers()
    type(ft_model_t) :: a, b
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: want(:)
    logical :: ok

    call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 64, st)
    call load(a, ok)
    if (.not. ok) return
    call start(a, kv, ws, 64)
    call ft_prefill_ref(a, kv, ws, ids(:12), st)
    want = ws%logits
    call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 64, st, n_next=1)
    call load(b, ok)
    call check(ok, "a file with prediction layers loads")
    if (.not. ok) return
    call check(b%hp%n_layers == 4, "they are not run")
    call check(b%weight_bytes == a%weight_bytes, "and not counted")
    call start(b, kv, ws, 64)
    call ft_prefill_ref(b, kv, ws, ids(:12), st)
    call check(ft_is_ok(st) .and. same(want, ws%logits), "and change nothing")
  end subroutine later_layers

  !> The plan must name every byte of the state, and the state must not grow.
  subroutine sizes()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_memory_plan_t) :: plan
    integer(int64) :: state, rows
    logical :: ok

    call ft_gen_synthetic_qwen35_gguf(path, 4, 4, 8, 64, st)
    call load(model, ok)
    if (.not. ok) return
    call start(model, kv, ws, 32)
    state = 2_int64 * 4_int64 * 3_int64 * (8 * 8 * 4 + (4 + 2 * 2) * 8 * 3)
    rows = 2_int64 * 4_int64 * 8_int64 * 32_int64
    call check(ft_kv_cache_bytes(kv) == state + rows, "bytes of the cache")
    call ft_memory_plan(model, 32, FT_KV_F32, plan, st)
    call check(ft_is_ok(st) .and. plan%kv == state + rows, "bytes in the plan")
  end subroutine sizes

  !> The end of the chat template says how a reply opens.
  subroutine thinking()
    character(len=*), parameter :: nl = achar(92) // "n", lf = achar(10)
    character(len=*), parameter :: head = "{%- if add_generation_prompt %}{{ '<|im_start|>assistant" // nl // "' }}{%- if "
    character(len=*), parameter :: closed = "{{ '<think>" // nl // nl // "</think>" // nl // nl // "' }}"
    character(len=*), parameter :: opened = "{{ '<think>" // nl // "' }}"

    call check(think_of(head // "enable_thinking is defined and enable_thinking is true %}" // opened // &
                        "{%- else %}" // closed // "{%- endif %}{%- endif %}") == FT_THINK_CLOSED, "closed unless asked")
    call check(think_of(head // "enable_thinking is defined and enable_thinking is false %}" // closed // &
                        "{%- else %}" // opened // "{%- endif %}{%- endif %}") == FT_THINK_OPEN, "open unless refused")
    call check(think_of(head // "enable_thinking is defined and enable_thinking is false %}" // closed // &
                        "{%- endif %}{%- endif %}") == FT_THINK_NONE, "nothing written, as Qwen 3")
    call check(think_of(opened // "no end") == FT_THINK_NONE, "only the end of the template counts")

    call check(ft_chat_drop_reasoning("<think>" // lf // "2+2" // lf // "</think>" // lf // lf // "4") == "4", "answer only")
    call check(ft_chat_drop_reasoning("<think>" // lf // "2+") == "", "a thought without an end is no answer")
    call check(ft_chat_drop_reasoning("<think></think>") == "", "nothing after the thought")
    call check(ft_chat_drop_reasoning("Write </think> to end it") == "Write </think> to end it", "no thought, no change")
    call check(ft_chat_drop_reasoning("") == "", "empty reply")
    call check(ft_chat_drop_reasoning("<think>The tag </think> ends it. So</think>4") == "4", "a thought that names its end")
  end subroutine thinking

  integer function think_of(template) result(think)
    character(len=*), intent(in) :: template
    type(ft_gguf_info_t) :: info
    type(ft_tokenizer_t) :: tok

    think = -1
    call ft_gen_synthetic_qwen35_gguf(path, 1, 1, 8, 64, st, template=template)
    call ft_gguf_inspect(path, info, st)
    if (ft_is_ok(st)) call ft_tokenizer_load_gguf(info, tok, st)
    call check(ft_is_ok(st), "tokenizer loads")
    if (ft_is_ok(st)) think = tok%think
  end function think_of

  subroutine characters()
    character(len=*), parameter :: acute = char(204) // char(129) ! U+0301

    call check(ft_is_letter(int(z'E9', int32)) .and. ft_is_letter(int(z'4E00', int32)) .and. &
               ft_is_letter(int(z'1E900', int32)), "letters")
    call check(.not. ft_is_letter(int(z'D7', int32)) .and. .not. ft_is_letter(int(z'301', int32)) .and. &
               .not. ft_is_letter(int(z'1F600', int32)) .and. .not. ft_is_letter(-1_int32), "not letters")
    call check(ft_is_mark(int(z'301', int32)) .and. ft_is_mark(int(z'94D', int32)) .and. &
               .not. ft_is_mark(int(z'61', int32)), "marks")
    call check(ft_is_number(int(z'35', int32)) .and. ft_is_number(int(z'BD', int32)) .and. &
               ft_is_number(int(z'2167', int32)) .and. .not. ft_is_number(int(z'61', int32)), "numbers")
    call check(ft_is_space(int(z'3000', int32)) .and. .not. ft_is_space(int(z'200B', int32)), "spaces")
    call check(pieces("ae" // acute // "b 12", "qwen35") == 4, "a mark stays in its word")
    call check(pieces("ae" // acute // "b 12", "qwen2") > 4, "Qwen 2 splits there")
  end subroutine characters

  integer function pieces(text, rule) result(n)
    character(len=*), intent(in) :: text, rule
    integer, allocatable :: first(:), length(:)
    call ft_bpe_pretokenize(text, rule, first, length, n)
  end function pieces
end program test_linear_attention
