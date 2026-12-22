!> Experts read on demand: the same bits as a loaded model at every budget, a
!> clear refusal below the smallest one, and no use of a damaged file.
program test_experts
  use fortransformer
  use ft_experts, only: ft_expert_fetch
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, &
                     GGML_TYPE_IQ4_XS
  implicit none
  character(len=*), parameter :: path = "test_experts.tmp.gguf"
  integer, parameter :: L = 2, E = 6, USED = 2, N = 11
  type(ft_status_t) :: st
  integer :: failed = 0

  call wipe()
  call every_budget("olmoe", GGML_TYPE_F32, .true.)
  call every_budget("qwen3moe", GGML_TYPE_F32, .false.)
  call every_budget("olmoe", GGML_TYPE_F16, .true.)
  call every_budget("olmoe", GGML_TYPE_Q8_0, .true.)
  call every_budget("qwen3moe", GGML_TYPE_Q4_0, .true.)
  call every_budget("olmoe", GGML_TYPE_Q4_K, .true.)
  call every_budget("qwen3moe", GGML_TYPE_Q6_K, .true.)
  call every_budget("olmoe", GGML_TYPE_IQ4_XS, .true.)
  call refusals()
  call changed_files()
  call replacement_order()
  call wipe()
  if (failed > 0) error stop 1
  print '(a)', "expert cache checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe()
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine make(arch, gtype, is_le)
    character(len=*), intent(in) :: arch
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    integer :: width

    ! K-quant blocks hold 256 weights. The other types need no more than 64.
    width = merge(256, 64, any(gtype == [GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS]))
    call ft_gen_synthetic_moe_gguf(path, arch, L, width, 4, 4, width, E, USED, 32, gtype, is_le, st)
    call check(ft_is_ok(st), "fixture: " // st%message)
  end subroutine make

  !> Logits after a batched prompt and after each of five decoded tokens.
  !> Path 1 is the reference, 2 optimized, 3 parallel and 4 parallel and
  !> deterministic.
  subroutine run(model, ws, path_id, logits, status)
    type(ft_model_t), intent(in) :: model
    type(ft_workspace_t), intent(inout) :: ws
    integer, intent(in) :: path_id
    real(real32), intent(out) :: logits(:, :)
    type(ft_status_t), intent(out) :: status
    type(ft_kv_cache_t) :: kv
    integer(int32) :: prompt(N), next
    integer :: i

    logits = 0.0
    prompt = [(int(mod(37 * i, 250), int32), i=1, N)]
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, status)
    if (.not. ft_is_ok(status)) return
    call ft_prefill_ref(model, kv, ws, prompt, status, use_opt=path_id == 2, use_par=path_id > 2, &
                        deterministic=path_id == 4)
    do i = 0, 5
      if (.not. ft_is_ok(status)) exit
      logits(:, i + 1) = ws%logits
      if (i == 5) exit
      next = int(17 * i + 3, int32)
      call ft_forward_token_ref(model, kv, ws, next, N + i, status, use_opt=path_id == 2, use_par=path_id > 2, &
                                deterministic=path_id == 4)
    end do
    call ft_kv_cache_free(kv)
  end subroutine run

  subroutine every_budget(arch, gtype, is_le)
    character(len=*), intent(in) :: arch
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    type(ft_model_t), allocatable :: whole, lean
    type(ft_workspace_t), allocatable :: ws
    real(real32), allocatable :: want(:, :), got(:, :)
    integer(int64) :: budget, held
    integer :: slots, s, pass

    allocate (whole, lean, ws)
    call make(arch, gtype, is_le)
    call ft_model_load(path, whole, st)
    call check(ft_is_ok(st), arch // " load")
    call ft_model_load(path, lean, st, experts_on_demand=.true.)
    call check(ft_is_ok(st), arch // " load without experts")
    if (failed > 0) return
    call check(.not. allocated(lean%layers(1)%wgate_exps(1)%raw) .and. &
               .not. allocated(lean%layers(1)%wgate_exps(1)%f32), "experts stay in the file")
    allocate (want(whole%hp%n_vocab, 6), got(whole%hp%n_vocab, 6))
    do pass = 1, 4
      call ft_workspace_init(ws, whole%hp, st, max_ctx=32)
      call run(whole, ws, pass, want, st)
      call check(ft_is_ok(st), arch // " loaded run")
      do slots = USED, L * E + 1
        call ft_workspace_init(ws, lean%hp, st, max_ctx=32)
        budget = lean%experts%copy_bytes + slots * lean%experts%largest + merge(1, 0, slots < L * E)
        call ft_expert_cache_init(ws%experts, lean%experts, budget, st)
        call check(ft_is_ok(st), arch // " cache: " // st%message)
        call run(lean, ws, pass, got, st)
        call check(ft_is_ok(st), arch // " cached run: " // st%message)
        call check(all(transfer(got, [0_int32]) == transfer(want, [0_int32])), arch // " same bits at every budget")
        held = size(ws%experts%copy, kind=int64)
        do s = 1, size(ws%experts%slot)
          held = held + payload(ws%experts%slot(s)%gate) + payload(ws%experts%slot(s)%up) + &
                 payload(ws%experts%slot(s)%down)
        end do
        call check(held <= budget, arch // " stays inside the budget")
        call check(ws%experts%bytes_read == ws%experts%misses * lean%experts%largest, arch // " bytes read")
        if (slots >= L * E) call check(ws%experts%misses <= L * E, arch // " reads each expert once")
        if (slots == USED) call check(ws%experts%misses > L * E, arch // " replaces experts")
        call ft_workspace_free(ws)
      end do
    end do
    call ft_model_free(whole)
    call ft_model_free(lean)
  end subroutine every_budget

  integer(int64) function payload(w) result(bytes)
    type(ft_weight_2d_t), intent(in) :: w
    bytes = 0_int64
    if (allocated(w%f32)) bytes = bytes + 4_int64 * size(w%f32, kind=int64)
    if (allocated(w%raw)) bytes = bytes + size(w%raw, kind=int64)
  end function payload

  subroutine refusals()
    type(ft_model_t), allocatable :: model
    type(ft_workspace_t), allocatable :: ws, second
    type(ft_memory_plan_t) :: plan
    type(ft_expert_cache_t) :: cache
    real(real32), allocatable :: got(:, :)
    integer(int64) :: least, whole

    allocate (model, ws, second)
    call make("olmoe", GGML_TYPE_Q8_0, .true.)
    call ft_model_load(path, model, st)
    whole = model%weight_bytes
    call ft_workspace_init(ws, model%hp, st, max_ctx=32)
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(.not. ft_is_ok(st), "a loaded model needs no cache")
    call ft_model_load(path, model, st, experts_on_demand=.true.)
    call check(ft_is_ok(st) .and. model%weight_bytes == whole, "file total is unchanged")
    call check(model%expert_bytes == L * E * model%experts%largest, "expert total")
    allocate (got(model%hp%n_vocab, 6))
    call run(model, ws, 3, got, st)
    call check(st%code == FT_ERR_INVALID_ARG, "a workspace without a cache is refused")
    least = ft_expert_cache_min_bytes(model%experts)
    call check(least == USED * model%experts%largest, "smallest budget")
    call ft_expert_cache_init(ws%experts, model%experts, least - 1_int64, st)
    call check(st%code == FT_ERR_LIMIT .and. .not. ws%experts%ready, "one byte too few")
    call ft_expert_cache_init(ws%experts, model%experts, -1_int64, st)
    call check(st%code == FT_ERR_LIMIT, "negative budget")
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(ft_is_ok(st) .and. size(ws%experts%slot) == L * E, "a huge budget needs no more slots than experts")
    call ft_expert_cache_init(second%experts, model%experts, least, st)
    call check(.not. ft_is_ok(st), "one open cache for each file")
    call ft_workspace_free(ws)
    call ft_expert_cache_init(second%experts, model%experts, least, st)
    call check(ft_is_ok(st), "freed workspace releases the file")
    call ft_expert_cache_init(second%experts, model%experts, least, st)
    call check(ft_is_ok(st), "a cache can be set up again")
    call ft_expert_cache_free(second%experts)
    call ft_expert_cache_free(cache)

    call ft_memory_plan(model, 32, FT_KV_F32, plan, st, expert_cache=least)
    call check(ft_is_ok(st) .and. plan%weights == whole - model%expert_bytes .and. plan%experts == least .and. &
               plan%steady == plan%weights + least + plan%kv + plan%workspace, "memory plan")
    call ft_memory_plan(model, 32, FT_KV_F32, plan, st, expert_cache=-1_int64)
    call check(.not. ft_is_ok(st), "memory plan refuses a negative cache")
    call ft_memory_plan(model, 32, FT_KV_F32, plan, st, expert_cache=least - 1_int64)
    call check(.not. ft_is_ok(st), "memory plan refuses what the cache refuses")
    call ft_memory_plan(model, 32, FT_KV_F32, plan, st, expert_cache=shiftr(huge(1_int64), 1))
    call check(ft_is_ok(st) .and. plan%experts == model%expert_bytes, "memory plan stops at every expert")
    call ft_model_load(path, model, st, experts_on_demand=.true., &
                       max_bytes=whole - model%expert_bytes + model%load_copy_bytes)
    call check(ft_is_ok(st), "weight budget leaves out the experts")
    call ft_model_free(model)
  end subroutine refusals

  subroutine changed_files()
    type(ft_model_t), allocatable :: model
    type(ft_workspace_t), allocatable :: ws
    real(real32), allocatable :: got(:, :)
    integer(int8) :: byte
    integer(int64) :: n_bytes
    integer :: u, slot
    type(ft_kv_cache_t) :: kv

    allocate (model, ws)
    call make("olmoe", GGML_TYPE_Q8_0, .true.)
    call ft_model_load(path, model, st, experts_on_demand=.true.)
    call check(ft_is_ok(st), "load before damage")
    n_bytes = model%experts%file(1)%n_bytes
    allocate (got(model%hp%n_vocab, 6))

    ! A header byte changes after loading.
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="readwrite")
    read (u, pos=200) byte
    write (u, pos=200) not(byte)
    close (u)
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(.not. ft_is_ok(st) .and. .not. ws%experts%ready, "changed header")
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="readwrite")
    write (u, pos=200) byte
    write (u, pos=n_bytes + 1_int64) byte
    close (u)
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(.not. ft_is_ok(st), "longer file")

    ! The stream ends early, as it does when a file is cut.
    call make("olmoe", GGML_TYPE_Q8_0, .true.)
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(ft_is_ok(st), "same content again is accepted")
    ws%experts%stream(1)%file_size = model%experts%part(3, L)%first + 1_int64
    call ft_expert_fetch(ws%experts, model%experts, L, E, slot, st)
    call check(.not. ft_is_ok(st) .and. slot == 0, "short read is an error")
    call check(ws%experts%place(E, L) == 0 .and. ws%experts%slot(1)%layer == 0, "no partial expert is kept")
    ws%experts%stream(1)%file_size = n_bytes
    call ft_expert_fetch(ws%experts, model%experts, L, E, slot, st)
    call check(ft_is_ok(st) .and. slot > 0, "the slot works after a failed read")

    ! A failed read during a token or a prompt leaves the positions as before.
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st)
    call ft_workspace_init(ws, model%hp, st, max_ctx=32)
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    call check(ft_is_ok(st), "setting up a workspace again closes its old file")
    call ft_prefill_ref(model, kv, ws, [1_int32, 2_int32, 3_int32], st, use_par=.true.)
    call check(ft_is_ok(st) .and. kv%n_used == 3, "three positions")
    call ft_expert_cache_init(ws%experts, model%experts, huge(1_int64), st)
    ws%experts%stream(1)%file_size = model%experts%part(1, L)%first
    call ft_forward_token_ref(model, kv, ws, 4_int32, 3, st, use_par=.true.)
    call check(.not. ft_is_ok(st) .and. kv%n_used == 3, "failed token leaves the KV cache as it was")
    call ft_prefill_ref(model, kv, ws, [4_int32, 5_int32, 6_int32], st, use_par=.true., start_pos0=3)
    call check(.not. ft_is_ok(st) .and. kv%n_used == 3, "failed prompt leaves the KV cache as it was")
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine changed_files

  !> The expert used longest ago leaves first, not the one read first.
  subroutine replacement_order()
    type(ft_model_t), allocatable :: model
    type(ft_expert_cache_t), allocatable :: cache
    integer :: slot

    allocate (model, cache)
    call make("olmoe", GGML_TYPE_Q8_0, .true.)
    call ft_model_load(path, model, st, experts_on_demand=.true.)
    call ft_expert_cache_init(cache, model%experts, ft_expert_cache_min_bytes(model%experts), st)
    call check(ft_is_ok(st) .and. size(cache%slot) == 2, "two slots")
    call ft_expert_fetch(cache, model%experts, 1, 1, slot, st)
    call ft_expert_fetch(cache, model%experts, 2, 2, slot, st)
    call ft_expert_fetch(cache, model%experts, 1, 1, slot, st)
    call ft_expert_fetch(cache, model%experts, 1, 3, slot, st)
    call check(cache%place(1, 1) > 0 .and. cache%place(2, 2) == 0 .and. cache%place(3, 1) > 0, "least recently used leaves")
    call check(cache%hits == 1 .and. cache%misses == 3, "hits and misses")
    call ft_expert_fetch(cache, model%experts, 2, 5, slot, st)
    call check(cache%place(1, 1) == 0 .and. cache%place(3, 1) > 0, "then the next one")

    ! Pretend the first layer uses a larger gate and the second a larger down
    ! tensor. Memory held must stay within one expert for each slot.
    model%experts%part(1, 1)%slice = 3 * model%experts%part(1, 1)%slice / 2
    model%experts%part(3, 2)%slice = 3 * model%experts%part(3, 2)%slice / 2
    model%experts%largest = max(sum(model%experts%part(:, 1)%slice), sum(model%experts%part(:, 2)%slice))
    call ft_expert_cache_init(cache, model%experts, ft_expert_cache_min_bytes(model%experts), st)
    call ft_expert_fetch(cache, model%experts, 2, 1, slot, st)
    call ft_expert_fetch(cache, model%experts, 2, 2, slot, st)
    call check(model%experts%part(1, 1)%first < model%experts%part(2, 1)%first, "gate comes before up in the file")
    cache%stream(1)%file_size = model%experts%part(2, 1)%first
    call ft_expert_fetch(cache, model%experts, 1, 1, slot, st)
    call check(.not. ft_is_ok(st), "second tensor fails")
    call check(payload(cache%slot(1)%gate) == model%experts%part(1, 1)%slice, "first tensor has its own size")
    call check(payload(cache%slot(1)%gate) + payload(cache%slot(1)%up) + payload(cache%slot(1)%down) <= &
               model%experts%largest, "mixed sizes stay inside one slot")
    call ft_expert_cache_free(cache)
    call ft_model_free(model)
  end subroutine replacement_order

end program test_experts
