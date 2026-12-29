!> Models whose layers mostly keep a fixed recurrent state. Every path must give
!> the same numbers, going back must never leave a wrong state behind, and
!> what cannot be done with such a state must be refused.
program test_linear_attention
  use fortransformer
  use ft_bpe, only: ft_bpe_pretokenize
  use ft_unicode, only: ft_is_letter, ft_is_mark, ft_is_number, ft_is_space
  use ft_deltanet, only: ft_deltanet_chunk_dc
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_Q8_0
  use ft_fixture_gen, only: ft_gen_synthetic_qwen35_gguf, ft_gen_synthetic_qwen35moe_gguf, &
                            ft_gen_synthetic_qwen2_gguf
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
  call multi_snapshot_chat()
  call speculative_linear()
  call qwen35moe_checks()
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
    state = int(1 + FT_RECURRENT_MAX_SNAPS, int64) * 4_int64 * 3_int64 * &
            (8 * 8 * 4 + (4 + 2 * 2) * 8 * 3)
    rows = 2_int64 * 4_int64 * 8_int64 * 32_int64
    call check(ft_kv_cache_bytes(kv) == state + rows, "bytes of the cache")
    call ft_memory_plan(model, 32, FT_KV_F32, plan, st)
    call check(ft_is_ok(st) .and. plan%kv == state + rows, "bytes in the plan")
  end subroutine sizes

  !> Multi-snapshot tile-end retention, gap-minimizing eviction past capacity,
  !> multi-turn chat edit resumption, and FTKV0002 save from interior snapshots.
  subroutine multi_snapshot_chat()
    character(len=*), parameter :: mpath = "test_lin_multi_snap_model.tmp"
    character(len=*), parameter :: spath = "test_lin_multi_snap_kv.tmp"
    integer, parameter :: N_LONG = 768
    integer, parameter :: edits(5) = [460, 350, 210, 90, 50]
    integer, parameter :: want_kept(5) = [448, 320, 192, 64, 0]
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv, kv_ref, kv_load
    type(ft_workspace_t) :: ws
    integer(int32) :: long_ids(N_LONG), alt_ids(512)
    integer(int32), allocatable :: read_ids(:)
    real(real32), allocatable :: want(:), got(:)
    character(len=64) :: id
    integer :: k, kept, pos, turn, t0, t1, n_v
    logical :: ok

    id = repeat("b", 64)
    long_ids = [(int(modulo(41 * k + k * k * 5 + 7, 280), int32), k=1, N_LONG)]
    call ft_gen_synthetic_qwen35_gguf(mpath, 4, 4, 8, N_LONG + 16, st)
    call ft_model_load(mpath, model, st)
    ok = ft_is_ok(st)
    call check(ok, "multi-snapshot model loads")
    if (.not. ok) then
      call drop(mpath)
      return
    end if
    n_v = model%hp%n_vocab
    call start(model, kv, ws, N_LONG + 16)
    call ft_model_cache_init(model, kv_ref, N_LONG + 16, st)
    call ft_model_cache_init(model, kv_load, N_LONG + 16, st)

    ! 1. 512-token prompt keeps all 7 tile ends (64..448) and resumes from each.
    call ft_prefill_ref(model, kv, ws, long_ids(1:512), st, use_par=.true.)
    call check(ft_is_ok(st), "512-token prefill")
    call check(ft_kv_cache_snap_count(kv) == 7, "512-token prefill keeps 7 tile snapshots")
    call check(kv%n_marked == 448, "latest tile snapshot is 448")

    ! Save interior snapshot 192 into FTKV0002 and verify bit-exact continuation.
    call ft_kv_cache_save(spath, kv, id, long_ids(1:192), st, n_used_override=192, replace=.true.)
    call check(ft_is_ok(st), "save interior snapshot 192")
    call ft_kv_cache_load(spath, kv_load, id, read_ids, st)
    call check(ft_is_ok(st) .and. kv_load%n_used == 192 .and. kv_load%n_seen == 192 .and. &
               kv_load%n_marked == 128, "loaded interior snapshot keeps earlier mark 128")
    call ft_prefill_ref(model, kv_load, ws, long_ids(193:260), st, use_par=.true., start_pos0=192)
    got = ws%logits(1:n_v)
    call ft_kv_cache_reset(kv_ref)
    call ft_prefill_ref(model, kv_ref, ws, long_ids(1:260), st, use_par=.true.)
    want = ws%logits(1:n_v)
    call check(same(want, got), "interior snapshot save/load matches uninterrupted run bit-for-bit")

    ! Rewind sequentially to progressively earlier edits in the same cache.
    do k = 1, size(edits)
      call ft_kv_cache_rewind(kv, edits(k), kept)
      call check(kept == want_kept(k), "multi-snapshot rewind hits exact tile end")
      alt_ids(1:512) = long_ids(1:512)
      alt_ids(edits(k) + 1) = int(modulo(int(alt_ids(edits(k) + 1)) + 13, 280), int32)
      call ft_prefill_ref(model, kv, ws, alt_ids(kept + 1:edits(k) + 12), st, use_par=.true., start_pos0=kept)
      got = ws%logits(1:n_v)
      call ft_kv_cache_reset(kv_ref)
      call ft_prefill_ref(model, kv_ref, ws, alt_ids(1:edits(k) + 12), st, use_par=.true.)
      want = ws%logits(1:n_v)
      call check(ft_is_ok(st) .and. same(want, got), "edited history matches uninterrupted bit-for-bit")
      ! Restore full 512 prompt only when checking later rewind independence is not needed;
      ! stepping backwards from 460 -> 350 -> 210 -> 90 -> 50 proves earlier snapshots survived!
    end do

    ! 2. Past FT_RECURRENT_MAX_SNAPS (768 tokens = 12 tiles): eviction keeps spread.
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, long_ids(1:N_LONG), st, use_par=.true.)
    call check(ft_is_ok(st) .and. ft_kv_cache_snap_count(kv) == FT_RECURRENT_MAX_SNAPS, &
               "long prompt caps snapshots at FT_RECURRENT_MAX_SNAPS")
    call check(kv%n_marked == 704, "latest tile snapshot kept at 704")
    call ft_kv_cache_rewind(kv, 270, kept)
    call check(kept >= 128 .and. kept <= 270, "eviction retains early checkpoint around 270")
    call ft_prefill_ref(model, kv, ws, long_ids(kept + 1:320), st, use_par=.true., start_pos0=kept)
    got = ws%logits(1:n_v)
    call ft_kv_cache_reset(kv_ref)
    call ft_prefill_ref(model, kv_ref, ws, long_ids(1:320), st, use_par=.true.)
    want = ws%logits(1:n_v)
    call check(same(want, got), "post-eviction rewind matches uninterrupted bit-for-bit")

    ! 3. Multi-turn chat with short turns (25 prompt + 25 decode per turn = 8 turns = 400 tokens).
    call ft_kv_cache_reset(kv)
    pos = 0
    do turn = 1, 8
      t0 = pos + 1
      t1 = pos + 25
      call ft_prefill_ref(model, kv, ws, long_ids(t0:t1), st, use_par=.true., start_pos0=pos)
      pos = t1
      do k = 1, 25
        call ft_forward_token_ref(model, kv, ws, long_ids(pos + 1), pos, st, use_par=.true.)
        pos = pos + 1
      end do
    end do
    call check(ft_kv_cache_snap_count(kv) >= 3, "short-turn multi-turn chat accumulates snapshots")
    call ft_kv_cache_rewind(kv, 260, kept)
    call check(kept > 0 .and. kept <= 260, "short-turn chat edit resumes from prior turn snapshot")
    call ft_prefill_ref(model, kv, ws, long_ids(kept + 1:290), st, use_par=.true., start_pos0=kept)
    got = ws%logits(1:n_v)
    call ft_kv_cache_reset(kv_ref)
    call ft_prefill_ref(model, kv_ref, ws, long_ids(1:290), st, use_par=.true.)
    want = ws%logits(1:n_v)
    call check(same(want, got), "multi-turn chat edit matches uninterrupted bit-for-bit")

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_kv_cache_free(kv_ref)
    call ft_kv_cache_free(kv_load)
    call ft_model_free(model)
    call drop(mpath)
    call drop(spath)
  end subroutine multi_snapshot_chat

  !> Speculative decoding (--draft) and prompt lookup (--lookup) on linear
  !> attention models: full acceptance, partial/full rejection, hybrid pairings,
  !> stochastic sampling, and bit-exact continuation parity.
  subroutine speculative_linear()
    character(len=*), parameter :: p_tgt = "test_lin_spec_tgt.tmp"
    character(len=*), parameter :: p_dft = "test_lin_spec_dft.tmp"
    character(len=*), parameter :: p_q2  = "test_lin_spec_q2.tmp"
    type(ft_model_t) :: mt, md, mq2
    type(ft_kv_cache_t) :: kvt, kvd, kvg, kvq2
    type(ft_workspace_t) :: wst, wsd, wsg, wsq2
    type(ft_rng_t) :: rng1, rng2
    type(ft_spec_stats_t) :: sstats
    integer(int32), allocatable :: g_ref(:), g_spec(:), g_sto1(:), g_sto2(:), g_lu(:)
    integer(int32) :: rep_prompt(36), next_tok
    real(real32), allocatable :: want_logits(:)
    integer :: mode, n_v, k
    logical :: do_opt, do_par, do_det

    call ft_gen_synthetic_qwen35_gguf(p_tgt, 4, 4, 8, 128, st)
    call ft_model_load(p_tgt, mt, st)
    call check(ft_is_ok(st), "speculative target qwen35 loads")
    call ft_gen_synthetic_qwen35_gguf(p_dft, 2, 2, 8, 128, st)
    call ft_model_load(p_dft, md, st)
    call check(ft_is_ok(st), "speculative draft qwen35 loads")
    call ft_gen_synthetic_qwen2_gguf(p_q2, 2, 32, 2, 1, 48, 128, .true., st)
    call ft_model_load(p_q2, mq2, st)
    call check(ft_is_ok(st), "speculative dense qwen2 loads")
    if (.not. (mt%loaded .and. md%loaded .and. mq2%loaded)) then
      call drop(p_tgt); call drop(p_dft); call drop(p_q2)
      return
    end if

    n_v = mt%hp%n_vocab
    call start(mt, kvt, wst, 128)
    call ft_model_cache_init(mt, kvg, 128, st)
    call ft_workspace_init(wsg, mt%hp, st, 128)
    call start(md, kvd, wsd, 128)
    call start(mq2, kvq2, wsq2, 128)

    ! 1. Same-model draft (100% accept) and mismatched draft (rejections) across ref/opt/par/det.
    do mode = 1, 4
      do_opt = (mode == 2)
      do_par = (mode == 3 .or. mode == 4)
      do_det = (mode == 4)
      call ft_kv_cache_reset(kvg)
      call ft_generate_greedy_ref(mt, kvg, wsg, ids(1:16), 14, g_ref, st, &
                                  stop_on_eos=.false., use_opt=do_opt, use_par=do_par, deterministic=do_det)
      call check(ft_is_ok(st) .and. size(g_ref) == 14, "linear greedy baseline")
      ! Advance one more token on greedy cache to capture exact post-decode recurrent state.
      next_tok = g_ref(14)
      call ft_forward_token_ref(mt, kvg, wsg, next_tok, 16 + 13, st, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det)
      want_logits = wsg%logits(1:n_v)

      ! 1a. Same model as draft (full acceptance path)
      call ft_rng_seed(rng1, 77_int64)
      call ft_generate_speculative(mt, kvt, wst, mt, kvg, wsg, ids(1:16), 14, 4, 0.0_real32, &
                                   rng1, g_spec, st, stop_on_eos=.false., &
                                   use_opt=do_opt, use_par=do_par, deterministic=do_det, spec_stats=sstats)
      call check(ft_is_ok(st) .and. size(g_spec) == 14 .and. all(g_spec == g_ref), &
                 "linear same-draft speculative bit-exact")
      call check(sstats%n_drafted > 0 .and. sstats%n_accepted == sstats%n_drafted, &
                 "linear same-draft 100% acceptance")

      ! 1b. Smaller mismatched linear draft (exercises rejection + snapshot rewind + batched replay)
      call ft_rng_seed(rng1, 77_int64)
      call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, ids(1:16), 14, 4, 0.0_real32, &
                                   rng1, g_spec, st, stop_on_eos=.false., &
                                   use_opt=do_opt, use_par=do_par, deterministic=do_det, spec_stats=sstats)
      call check(ft_is_ok(st) .and. size(g_spec) == 14 .and. all(g_spec == g_ref), &
                 "linear mismatched-draft speculative bit-exact")
      call check(sstats%n_drafted > 0 .and. sstats%n_accepted < sstats%n_drafted, &
                 "linear mismatched-draft exercised rejections")
      ! Verify post-speculative recurrent state is bit-exact when continuing generation!
      call check(kvt%n_used == 16 + 14 .and. kvt%n_seen == 16 + 14, "speculative leaves exact n_seen")
      call ft_forward_token_ref(mt, kvt, wst, ids(35), 16 + 14, st, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det)
      call ft_kv_cache_reset(kvg)
      call ft_prefill_ref(mt, kvg, wsg, ids(1:16), st, use_opt=do_opt, use_par=do_par, deterministic=do_det)
      do k = 1, 14
        call ft_forward_token_ref(mt, kvg, wsg, g_ref(k), 16 + k - 1, st, &
                                  use_opt=do_opt, use_par=do_par, deterministic=do_det)
      end do
      call ft_forward_token_ref(mt, kvg, wsg, ids(35), 16 + 14, st, &
                                use_opt=do_opt, use_par=do_par, deterministic=do_det)
      call check(same(wsg%logits(1:n_v), wst%logits(1:n_v)), &
                 "post-speculative linear state matches uninterrupted bit-for-bit")
    end do

    ! 2. Hybrid pairings: linear target + dense draft, and dense target + linear draft.
    call ft_kv_cache_reset(kvg)
    call ft_generate_greedy_ref(mt, kvg, wsg, ids(1:16), 10, g_ref, st, stop_on_eos=.false., use_par=.true.)
    call ft_rng_seed(rng1, 91_int64)
    call ft_generate_speculative(mt, kvt, wst, mq2, kvq2, wsq2, ids(1:16), 10, 4, 0.0_real32, &
                                 rng1, g_spec, st, stop_on_eos=.false., use_par=.true.)
    call check(ft_is_ok(st) .and. size(g_spec) == 10 .and. all(g_spec == g_ref), &
               "linear target + dense draft bit-exact")

    call ft_kv_cache_reset(kvq2)
    call ft_generate_greedy_ref(mq2, kvq2, wsq2, ids(1:16), 10, g_ref, st, stop_on_eos=.false., use_par=.true.)
    call ft_rng_seed(rng1, 91_int64)
    call ft_generate_speculative(mq2, kvq2, wsq2, md, kvd, wsd, ids(1:16), 10, 4, 0.0_real32, &
                                 rng1, g_spec, st, stop_on_eos=.false., use_par=.true.)
    call check(ft_is_ok(st) .and. size(g_spec) == 10 .and. all(g_spec == g_ref), &
               "dense target + linear draft bit-exact")

    ! 3. Stochastic speculative sampling (temp > 0) on linear attention is deterministic by seed.
    call ft_rng_seed(rng1, 12345_int64)
    call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, ids(1:16), 12, 3, 0.7_real32, &
                                 rng1, g_sto1, st, stop_on_eos=.false., use_par=.true.)
    call ft_rng_seed(rng2, 12345_int64)
    call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, ids(1:16), 12, 3, 0.7_real32, &
                                 rng2, g_sto2, st, stop_on_eos=.false., use_par=.true.)
    call check(ft_is_ok(st) .and. size(g_sto1) == 12 .and. all(g_sto1 == g_sto2), &
               "stochastic linear speculative reproducible by seed")

    ! 4. Prompt lookup (--lookup) on linear attention across ref/opt/par/det.
    ! Build a prompt containing the first greedy token twice so n-gram lookup fires!
    call ft_kv_cache_reset(kvg)
    call ft_generate_greedy_ref(mt, kvg, wsg, ids(1:12), 16, g_ref, st, stop_on_eos=.false., use_par=.true.)
    rep_prompt(1:12) = ids(1:12)
    rep_prompt(13:18) = g_ref(1:6)
    rep_prompt(19:24) = g_ref(1:6)
    rep_prompt(25:36) = ids(1:12)
    do mode = 1, 4
      do_opt = (mode == 2)
      do_par = (mode == 3 .or. mode == 4)
      do_det = (mode == 4)
      call ft_kv_cache_reset(kvg)
      call ft_generate_greedy_ref(mt, kvg, wsg, rep_prompt, 16, g_ref, st, &
                                  stop_on_eos=.false., use_opt=do_opt, use_par=do_par, deterministic=do_det)
      call ft_generate_prompt_lookup(mt, kvt, wst, rep_prompt, 16, 1, 4, g_lu, st, &
                                     stop_on_eos=.false., use_opt=do_opt, use_par=do_par, &
                                     deterministic=do_det, spec_stats=sstats)
      call check(ft_is_ok(st) .and. size(g_lu) == 16 .and. all(g_lu == g_ref), &
                 "linear prompt lookup bit-exact")
      if (mode == 3) call check(sstats%n_drafted > 0, "linear prompt lookup exercised n-gram drafts")
    end do

    call ft_workspace_free(wst); call ft_workspace_free(wsd)
    call ft_workspace_free(wsg); call ft_workspace_free(wsq2)
    call ft_kv_cache_free(kvt); call ft_kv_cache_free(kvd)
    call ft_kv_cache_free(kvg); call ft_kv_cache_free(kvq2)
    call ft_model_free(mt); call ft_model_free(md); call ft_model_free(mq2)
    call drop(p_tgt); call drop(p_dft); call drop(p_q2)
  end subroutine speculative_linear

  !> Qwen3.5 MoE (qwen35moe): routed experts + gated shared expert, ref/opt/par
  !> parity, --expert-cache on-demand streaming, FTKV0002 save/load, multi-snapshot
  !> rewind, speculative --draft/--lookup, and planted negative controls.
  subroutine qwen35moe_checks()
    character(len=*), parameter :: p_f32  = "test_lin_q35moe_f32.tmp"
    character(len=*), parameter :: p_q8   = "test_lin_q35moe_q8.tmp"
    character(len=*), parameter :: p_kv   = "test_lin_q35moe_kv.tmp"
    character(len=*), parameter :: p_bad1 = "test_lin_q35moe_bad1.tmp"
    character(len=*), parameter :: p_bad2 = "test_lin_q35moe_bad2.tmp"
    character(len=*), parameter :: p_bad3 = "test_lin_q35moe_bad3.tmp"
    type(ft_model_t) :: m_res, m_od, m_q8
    type(ft_kv_cache_t) :: kv1, kv2, kv_res
    type(ft_workspace_t) :: ws1, ws2, ws_res
    type(ft_memory_plan_t) :: plan
    type(ft_rng_t) :: rng
    integer(int32), allocatable :: g_ref(:), g_spec(:), g_lu(:), read_ids(:)
    real(real32), allocatable :: l_ref(:), l_opt(:), l_par(:), l_batch(:), l_od(:), l_det(:)
    character(len=64) :: id
    integer(int64) :: min_ec
    integer :: n_v, kept, t
    logical :: ok

    id = repeat("c", 64)
    ! 1. F32 qwen35moe with unequal n_ff_exp (32) and n_ff_shexp (48) + nextn=1.
    call ft_gen_synthetic_qwen35moe_gguf(p_f32, 4, 4, 8, 32, 48, 4, 2, 160, GGML_TYPE_F32, st, n_next=1)
    call check(ft_is_ok(st), "gen synthetic qwen35moe F32")
    call ft_model_load(p_f32, m_res, st)
    ok = ft_is_ok(st)
    call check(ok, "load synthetic qwen35moe F32: " // st%message)
    if (.not. ok) then
      call drop(p_f32)
      return
    end if
    call check(m_res%hp%arch == "qwen35moe" .and. m_res%hp%n_layers == 4 .and. &
               m_res%hp%n_recurrent == 3 .and. m_res%hp%n_experts == 4 .and. &
               m_res%hp%n_experts_used == 2 .and. m_res%hp%n_ff_exp == 32 .and. &
               m_res%hp%n_ff_shexp == 48 .and. m_res%hp%moe_norm_weights .and. &
               m_res%hp%gated_attention, "qwen35moe metadata and flags")
    call check(m_res%expert_bytes > 0_int64 .and. m_res%expert_bytes < m_res%weight_bytes, &
               "qwen35moe separates routed expert bytes from resident weights")

    n_v = m_res%hp%n_vocab
    call start(m_res, kv1, ws1, 160)
    call ft_model_cache_init(m_res, kv2, 160, st)
    call ft_workspace_init(ws2, m_res%hp, st, 160)

    ! Parity across ref, opt, par, batched prefill, and deterministic on F32 qwen35moe.
    call ft_prefill_ref(m_res, kv1, ws1, ids(1:30), st, use_opt=.false., use_par=.false.)
    l_ref = ws1%logits(1:n_v)
    call ft_kv_cache_reset(kv1)
    do t = 1, 30
      call ft_forward_token_ref(m_res, kv1, ws1, ids(t), t - 1, st, use_opt=.true.)
    end do
    l_opt = ws1%logits(1:n_v)
    call ft_kv_cache_reset(kv1)
    do t = 1, 30
      call ft_forward_token_ref(m_res, kv1, ws1, ids(t), t - 1, st, use_par=.true.)
    end do
    l_par = ws1%logits(1:n_v)
    call ft_kv_cache_reset(kv1)
    call ft_prefill_ref(m_res, kv1, ws1, ids(1:30), st, use_par=.true.)
    l_batch = ws1%logits(1:n_v)
    call check(maxval(abs(l_opt - l_ref)) < 1.0e-4_real32, "qwen35moe F32 opt near ref")
    call check(same(l_opt, l_par), "qwen35moe F32 par == opt bit-exact")
    call check(same(l_par, l_batch), "qwen35moe F32 batched prefill == single tokens bit-exact")

    call ft_kv_cache_reset(kv1)
    do t = 1, 30
      call ft_forward_token_ref(m_res, kv1, ws1, ids(t), t - 1, st, use_par=.true., deterministic=.true.)
    end do
    l_det = ws1%logits(1:n_v)
    call ft_kv_cache_reset(kv1)
    call ft_prefill_ref(m_res, kv1, ws1, ids(1:30), st, use_par=.true., deterministic=.true.)
    call check(same(l_det, ws1%logits(1:n_v)), "qwen35moe F32 deterministic batch == token bit-exact")

    ! 2. Q8_0 qwen35moe + --expert-cache (experts_on_demand) bit-exact parity + memory plan.
    call ft_gen_synthetic_qwen35moe_gguf(p_q8, 4, 4, 8, 32, 32, 4, 2, 160, GGML_TYPE_Q8_0, st)
    call check(ft_is_ok(st), "gen synthetic qwen35moe Q8_0")
    call ft_model_load(p_q8, m_q8, st)
    call ft_model_load(p_q8, m_od, st, experts_on_demand=.true.)
    call check(ft_is_ok(st) .and. m_q8%loaded .and. m_od%loaded, "load qwen35moe Q8_0 resident and on-demand")
    if (m_q8%loaded .and. m_od%loaded) then
      min_ec = ft_expert_cache_min_bytes(m_od%experts)
      call ft_memory_plan(m_od, 160, FT_KV_F32, plan, st, expert_cache=min_ec - 1_int64)
      call check(st%code == FT_ERR_LIMIT, "qwen35moe expert cache under-budget refused")
      call ft_memory_plan(m_od, 160, FT_KV_F32, plan, st, expert_cache=min_ec)
      call check(ft_is_ok(st) .and. plan%experts == min_ec, "qwen35moe expert cache plan exact")

      call start(m_q8, kv1, ws1, 160)
      call start(m_od, kv2, ws2, 160)
      call ft_expert_cache_init(ws2%experts, m_od%experts, min_ec, st)
      call check(ft_is_ok(st), "qwen35moe expert cache init at minimum budget")

      call ft_prefill_ref(m_q8, kv1, ws1, ids(1:90), st, use_par=.true.)
      l_par = ws1%logits(1:n_v)
      call ft_prefill_ref(m_od, kv2, ws2, ids(1:90), st, use_par=.true.)
      l_od = ws2%logits(1:n_v)
      call check(ft_is_ok(st) .and. same(l_par, l_od), "qwen35moe --expert-cache prefill bit-exact")
      call check(ws2%experts%misses > 0_int64, "qwen35moe --expert-cache streamed experts from disk")

      call ft_forward_token_ref(m_q8, kv1, ws1, ids(91), 90, st, use_par=.true.)
      call ft_forward_token_ref(m_od, kv2, ws2, ids(91), 90, st, use_par=.true.)
      call check(ft_is_ok(st) .and. same(ws1%logits(1:n_v), ws2%logits(1:n_v)), &
                 "qwen35moe --expert-cache decode token bit-exact")

      ! FTKV0002 save/load + multi-snapshot rewind on qwen35moe
      call ft_kv_cache_save(p_kv, kv1, id, ids(1:91), st, replace=.true.)
      call check(ft_is_ok(st), "qwen35moe FTKV0002 save")
      call ft_kv_cache_load(p_kv, kv2, id, read_ids, st)
      call check(ft_is_ok(st) .and. kv2%n_used == 91 .and. kv2%n_marked == 64, "qwen35moe FTKV0002 load")
      call ft_kv_cache_rewind(kv2, 70, kept)
      call check(kept == 64, "qwen35moe rewind hits tile snapshot 64")
      call ft_prefill_ref(m_od, kv2, ws2, ids(65:91), st, use_par=.true., start_pos0=64)
      call check(ft_is_ok(st) .and. same(ws1%logits(1:n_v), ws2%logits(1:n_v)), &
                 "qwen35moe resumed from snapshot matches bit-for-bit")

      ! Speculative --draft and --lookup on qwen35moe
      call start(m_res, kv_res, ws_res, 160)
      call ft_kv_cache_reset(kv1)
      call ft_generate_greedy_ref(m_q8, kv1, ws1, ids(1:16), 10, g_ref, st, stop_on_eos=.false., use_par=.true.)
      call ft_rng_seed(rng, 55_int64)
      call ft_generate_speculative(m_q8, kv1, ws1, m_res, kv_res, ws_res, ids(1:16), 10, 3, 0.0_real32, &
                                   rng, g_spec, st, stop_on_eos=.false., use_par=.true.)
      call check(ft_is_ok(st) .and. allocated(g_spec), "qwen35moe --draft succeeded")
      if (ft_is_ok(st) .and. allocated(g_spec)) then
        call check(size(g_spec) == 10 .and. all(g_spec == g_ref), "qwen35moe --draft bit-exact")
      end if
      call ft_generate_prompt_lookup(m_q8, kv1, ws1, ids(1:20), 10, 1, 3, g_lu, st, &
                                     stop_on_eos=.false., use_par=.true.)
      call ft_kv_cache_reset(kv1)
      call ft_generate_greedy_ref(m_q8, kv1, ws1, ids(1:20), 10, g_ref, st, stop_on_eos=.false., use_par=.true.)
      call check(ft_is_ok(st) .and. allocated(g_lu), "qwen35moe --lookup succeeded")
      if (ft_is_ok(st) .and. allocated(g_lu)) then
        call check(size(g_lu) == 10 .and. all(g_lu == g_ref), "qwen35moe --lookup bit-exact")
      end if

      ! Planted sensitivity check: zeroing shared expert weights changes logits.
      call ft_kv_cache_reset(kv_res)
      call ft_prefill_ref(m_res, kv_res, ws_res, ids(1:12), st, use_par=.true.)
      l_par = ws_res%logits(1:n_v)
      m_res%layers(1)%wmoe_shexp_gate%f32 = -50.0_real32
      call ft_kv_cache_reset(kv_res)
      call ft_prefill_ref(m_res, kv_res, ws_res, ids(1:12), st, use_par=.true.)
      call check(maxval(abs(ws_res%logits(1:n_v) - l_par)) > 1.0e-4_real32, &
                 "qwen35moe shared expert gate actively contributes to logits")
      call ft_workspace_free(ws_res)
      call ft_kv_cache_free(kv_res)
    end if

    ! 3. Planted negative controls on qwen35moe metadata and tensors.
    call ft_gen_synthetic_qwen35moe_gguf(p_bad1, 4, 4, 8, 32, 32, 4, 2, 64, GGML_TYPE_F32, st)
    call patch_file(p_bad1, "qwen35moe.expert_count" // i32(4), i32(0))
    call refused_file(p_bad1, "qwen35moe expert_count=0")

    call ft_gen_synthetic_qwen35moe_gguf(p_bad2, 4, 4, 8, 32, 32, 4, 2, 64, GGML_TYPE_F32, st)
    call patch_file(p_bad2, "qwen35moe.expert_used_count" // i32(4), i32(9))
    call refused_file(p_bad2, "qwen35moe expert_used_count > expert_count")

    call ft_gen_synthetic_qwen35moe_gguf(p_bad3, 4, 4, 8, 32, 32, 4, 2, 64, GGML_TYPE_F32, st)
    call patch_file(p_bad3, "blk.0.", "ffn_gate_badxx.weight", "ffn_gate_shexp.weight")
    call refused_file(p_bad3, "qwen35moe unknown/missing shared expert tensor")

    call ft_workspace_free(ws1); call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1); call ft_kv_cache_free(kv2)
    call ft_model_free(m_res); call ft_model_free(m_od)
    call ft_model_free(m_q8)
    call drop(p_f32); call drop(p_q8); call drop(p_kv)
    call drop(p_bad1); call drop(p_bad2); call drop(p_bad3)
  end subroutine qwen35moe_checks

  subroutine refused_file(fname, what)
    character(len=*), intent(in) :: fname, what
    type(ft_model_t), allocatable :: model

    allocate (model)
    call ft_model_load(fname, model, st)
    call check(.not. ft_is_ok(st), "refused: " // what)
  end subroutine refused_file

  subroutine patch_file(fname, mark, new, old)
    character(len=*), intent(in) :: fname, mark, new
    character(len=*), intent(in), optional :: old
    character(len=:), allocatable :: bytes
    integer :: u, n, at

    open (newunit=u, file=fname, access="stream", form="unformatted", status="old", action="readwrite")
    inquire (unit=u, size=n)
    allocate (character(len=n) :: bytes)
    read (u) bytes
    at = index(bytes, mark)
    if (present(old)) at = index(bytes, mark // old)
    call check(at > 0, "patch_file point")
    if (at > 0) write (u, pos=at + len(mark)) new
    close (u)
  end subroutine patch_file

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
