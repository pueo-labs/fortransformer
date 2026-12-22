!> Session memory plans, budget refusal, repeated lifecycles and grouped reuse.
program test_memory
  use, intrinsic :: iso_fortran_env, only: int16, int32, int64, real32
  use fortransformer
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K
  use ft_f16, only: ft_f32_to_f16_bits
  use ft_kernels_ref, only: ft_attention_gqa_f16kv_ref
  use ft_kernels_par, only: ft_attention_gqa_f16kv_grouped_dc, ft_grouped_heads_fit
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf, ft_fixture_truncate_file
  implicit none
  character(len=*), parameter :: path = "test_memory.tmp", cut = "test_memory_cut.tmp"
  type(ft_status_t) :: st

  call grouped_attention()
  call plans_and_budgets()
  call lifecycles()
  call grouped_experts("olmoe", GGML_TYPE_F32, 64, 32)
  call grouped_experts("olmoe", GGML_TYPE_Q8_0, 64, 32)
  call grouped_experts("qwen3moe", GGML_TYPE_Q8_0, 64, 32)
  call grouped_experts("olmoe", GGML_TYPE_Q4_K, 256, 256)
  call remove(path)
  call remove(cut)
  print '(a)', "test_memory: plans, budgets, lifecycles and grouped reuse passed"

contains

  subroutine check(ok, message)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: message
    if (ok) return
    print '(2a)', "FAIL: ", message
    error stop 1
  end subroutine check

  subroutine remove(file)
    character(len=*), intent(in) :: file
    integer :: u, ios
    open (newunit=u, file=file, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine remove

  !> Every group width from 1 to 9 heads, odd widths and a sliding window.
  subroutine grouped_attention()
    integer, parameter :: dims(6) = [1, 31, 32, 33, 128, 256], n_pos = 11
    integer :: d, group, i, j, t, nh
    integer, parameter :: nkv = 3
    real(real32), allocatable :: q(:), a(:), b(:), s1(:), p1(:), s2(:, :), p2(:, :)
    integer(int16), allocatable :: k(:, :, :), v(:, :, :)

    do j = 1, size(dims)
      d = dims(j)
      allocate (k(d, nkv, n_pos), v(d, nkv, n_pos), s1(n_pos), p1(n_pos))
      do t = 1, n_pos
        do i = 1, d * nkv
          k(mod(i - 1, d) + 1, (i - 1) / d + 1, t) = ft_kv_bits(sin(real(7 * i + 13 * t, real32)))
          v(mod(i - 1, d) + 1, (i - 1) / d + 1, t) = ft_kv_bits(cos(real(5 * i + 3 * t, real32)))
        end do
      end do
      do group = 1, 9
        nh = nkv * group
        allocate (q(nh * d), a(nh * d), b(nh * d), s2(n_pos, nh), p2(n_pos, nh))
        q = [(sin(real(3 * i + group, real32)), i=1, nh * d)]
        do i = 1, 2
          t = merge(1, 6, i == 1)
          call ft_attention_gqa_f16kv_ref(a, q, k, v, n_pos, nh, nkv, d, s1, p1, t)
          call ft_attention_gqa_f16kv_grouped_dc(b, q, k, v, n_pos, nh, nkv, d, s2, p2, t)
          call check(all(transfer(a, [0_int32]) == transfer(b, [0_int32])), "grouped attention bits")
        end do
        deallocate (q, a, b, s2, p2)
      end do
      deallocate (k, v, s1, p1)
    end do
    call check(ft_grouped_heads_fit(16, 8, 128) .and. ft_grouped_heads_fit(32, 8, 128), "wide groups")
    call check(.not. ft_grouped_heads_fit(16, 16, 128), "no sharing")
    call check(.not. ft_grouped_heads_fit(14, 2, 64), "too few tasks")
    call check(.not. ft_grouped_heads_fit(32, 8, 257), "head too wide")
    call check(.not. ft_grouped_heads_fit(9, 8, 64) .and. .not. ft_grouped_heads_fit(0, 0, 0), "bad shape")
  end subroutine grouped_attention

  pure integer(int16) function ft_kv_bits(x) result(bits)
    real(real32), intent(in) :: x
    integer(int32) :: u
    u = ft_f32_to_f16_bits(x)
    if (u >= 32768_int32) u = u - 65536_int32
    bits = int(u, int16)
  end function ft_kv_bits

  integer(int64) function workspace_payload(ws) result(n)
    type(ft_workspace_t), intent(in) :: ws
    n = 4_int64 * (size(ws%x) + size(ws%xb) + size(ws%xb2) + size(ws%q) + size(ws%k) + size(ws%v) + &
      size(ws%att_out) + size(ws%hb) + size(ws%hb2) + size(ws%hb_out) + size(ws%logits) + &
      size(ws%rope_cs) + size(ws%rope_sn) + size(ws%att_scores) + size(ws%att_probs) + &
      size(ws%att_scores_2d) + size(ws%att_probs_2d) + size(ws%act_q8_scales) + &
      size(ws%act_qk_scales) + size(ws%act_qk_bsums) + size(ws%moe_logits) + size(ws%moe_probs) + &
      size(ws%moe_out) + size(ws%moe_sel) + size(ws%moe_sel_w) + size(ws%moe_picked) + &
      size(ws%moe_x_q8_sc) + size(ws%moe_x_qk_sc) + size(ws%moe_x_qk_bs)) + &
      size(ws%act_q8_vals) + size(ws%act_qk_vals) + size(ws%moe_x_q8_q) + size(ws%moe_x_qk_q)
  end function workspace_payload

  subroutine plans_and_budgets()
    type(ft_model_t) :: model
    type(ft_workspace_t) :: ws
    type(ft_kv_cache_t) :: kv
    type(ft_hparams_t) :: huge_hp
    type(ft_memory_plan_t) :: plan
    integer(int32) :: kind_kv
    integer(int64) :: need

    call ft_gen_synthetic_moe_gguf(path, "olmoe", 2, 64, 4, 4, 32, 4, 2, 32, GGML_TYPE_F32, .true., st)
    call check(ft_is_ok(st), "fixture")
    call ft_model_load(path, model, st, header_only=.true.)
    call check(ft_is_ok(st) .and. .not. model%loaded, "header only load")
    call check(.not. allocated(model%layers) .and. model%weight_bytes > 0, "no weights read")
    ! The largest F32 matrix is the 64 by 285 embedding.
    call check(model%load_copy_bytes == 4_int64 * 64 * 285, "loading copy")
    need = model%weight_bytes + model%load_copy_bytes

    call ft_model_load(path, model, st, max_bytes=need - 1)
    call check(st%code == FT_ERR_LIMIT .and. .not. model%loaded, "refuse one byte under budget")
    call ft_model_load(path, model, st, max_bytes=-1_int64)
    call check(st%code == FT_ERR_LIMIT, "refuse negative budget")
    call ft_model_load(path, model, st, max_bytes=need)
    call check(ft_is_ok(st) .and. model%loaded, "valid load after refusal")

    do kind_kv = FT_KV_F32, FT_KV_Q8_0
      call ft_memory_plan(model, 17, kind_kv, plan, st)
      call check(ft_is_ok(st), "plan")
      call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 17, st, kind_kv)
      call check(ft_is_ok(st) .and. plan%kv == ft_kv_cache_bytes(kv), "KV bytes")
      call ft_workspace_init(ws, model%hp, st, 17)
      call check(ft_is_ok(st) .and. plan%workspace == workspace_payload(ws), "workspace bytes")
      call check(plan%steady == plan%weights + plan%kv + plan%workspace, "steady total")
      call check(plan%peak >= plan%steady + plan%prefill, "peak total")
      call ft_memory_plan(model, 17, kind_kv, plan, st, budget=plan%peak)
      call check(ft_is_ok(st), "exact budget")
      call ft_memory_plan(model, 17, kind_kv, plan, st, budget=plan%peak - 1)
      call check(st%code == FT_ERR_LIMIT .and. plan%peak > 0, "one byte short")
    end do
    call check(ft_prefill_bytes(model%hp, 1, 17) == 0_int64, "one token needs no tile")
    call ft_memory_plan(model, 17, FT_KV_F32, plan, st, n_prompt=3)
    need = plan%prefill
    call ft_memory_plan(model, 17, FT_KV_F32, plan, st, n_prompt=3, all_logits=.true.)
    call check(plan%prefill - need == 4_int64 * 3 * model%hp%n_vocab, "scores for every position")
    call ft_memory_plan(model, 33, FT_KV_F32, plan, st)
    call check(st%code == FT_ERR_INVALID_ARG .and. plan%peak == 0, "context beyond model")
    call ft_memory_plan(model, 17, 9_int32, plan, st)
    call check(st%code == FT_ERR_INVALID_ARG, "cache type")
    call ft_memory_plan(model, 17, FT_KV_F32, plan, st, n_prompt=18)
    call check(st%code == FT_ERR_INVALID_ARG, "prompt beyond context")

    ! A hostile shape must not wrap a default integer or reach the allocator.
    huge_hp = model%hp
    huge_hp%n_heads = 65536
    huge_hp%d_head = 65536
    call ft_workspace_init(ws, huge_hp, st, 17)
    call check(st%code == FT_ERR_LIMIT .and. .not. ws%initialized, "oversized heads")
    huge_hp = model%hp
    huge_hp%n_ctx = 1048576
    huge_hp%n_heads = 1048576
    huge_hp%d_head = 1
    call ft_workspace_init(ws, huge_hp, st)
    call check(st%code == FT_ERR_LIMIT .and. .not. ws%initialized, "oversized scores")
    call ft_workspace_init(ws, model%hp, st, 17)
    call check(ft_is_ok(st), "workspace after refusal")
    call ft_model_free(model)
    call ft_memory_plan(model, 17, FT_KV_F32, plan, st)
    call check(st%code == FT_ERR_INVALID_ARG .and. plan%peak == 0, "no plan for a freed model")
  end subroutine plans_and_budgets

  !> Repeat a full session life and require unchanged logits.
  subroutine lifecycles()
    real(real32), allocatable :: first(:)
    integer :: round, u
    integer(int64) :: bytes

    open (newunit=u, file=path, status="old", action="read", access="stream", form="unformatted")
    inquire (unit=u, size=bytes)
    close (u)
    call ft_fixture_truncate_file(path, cut, bytes - 1, st)
    call check(ft_is_ok(st), "truncated copy")
    do round = 1, 25
      call one_life(first)
    end do
  end subroutine lifecycles

  !> Interleave two sessions over one model and fail in between.
  subroutine one_life(first)
    real(real32), allocatable, intent(inout) :: first(:)
    type(ft_model_t) :: model
    type(ft_workspace_t) :: a, b
    type(ft_kv_cache_t) :: ka, kb
    integer(int32), parameter :: ids(3) = [1_int32, 12_int32, 25_int32]

    call ft_model_load(path, model, st)
    call check(ft_is_ok(st), "reload")
    call ft_workspace_init(a, model%hp, st, 8)
    call ft_kv_cache_init(ka, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 8, st, FT_KV_F16)
    call ft_workspace_init(b, model%hp, st, 5)
    call ft_kv_cache_init(kb, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 5, st, FT_KV_F16)
    call ft_prefill_ref(model, ka, a, ids, st, use_par=.true.)
    call check(ft_is_ok(st), "session A")
    if (.not. allocated(first)) first = a%logits
    call check(all(transfer(first, [0_int32]) == transfer(a%logits, [0_int32])), "state drift")
    call ft_prefill_ref(model, kb, b, [ids, ids], st, use_par=.true.)
    call check(st%code == FT_ERR_LIMIT, "over context")
    call ft_prefill_ref(model, kb, b, ids, st, use_par=.true.)
    call check(ft_is_ok(st), "session B after refusal")
    call check(all(transfer(first, [0_int32]) == transfer(b%logits, [0_int32])), "sessions independent")
    call refuse_truncated()
    call ft_workspace_free(a)
    call ft_kv_cache_free(ka)
    call ft_prefill_ref(model, ka, a, ids, st, use_par=.true.)
    call check(.not. ft_is_ok(st), "freed session")
    call ft_workspace_free(b)
    call ft_workspace_free(b)
    call ft_kv_cache_free(kb)
    call ft_model_free(model)
    call ft_prefill_ref(model, kb, b, ids, st)
    call check(.not. ft_is_ok(st), "freed model")
  end subroutine one_life

  subroutine refuse_truncated()
    type(ft_model_t) :: broken

    call ft_model_load(cut, broken, st)
    call check(.not. ft_is_ok(st) .and. .not. broken%loaded, "truncated model")
  end subroutine refuse_truncated

  !> Grouped tiles must equal one token at a time for every logit.
  subroutine grouped_experts(arch, gtype, embd, ff)
    character(len=*), intent(in) :: arch
    integer(int32), intent(in) :: gtype
    integer, intent(in) :: embd, ff
    integer, parameter :: n = 67
    integer, parameter :: tiles(4) = [2, 3, 63, 64]
    type(ft_model_t) :: model
    type(ft_workspace_t) :: ws
    type(ft_kv_cache_t) :: kv
    integer(int32) :: ids(n)
    real(real32), allocatable :: want(:), all_logits(:, :)
    integer :: i, pass
    logical :: opt, det

    call ft_gen_synthetic_moe_gguf(path, arch, 2, embd, 4, 2, ff, 6, 2, n, gtype, .true., st)
    call check(ft_is_ok(st), "MoE fixture")
    call ft_model_load(path, model, st)
    call check(ft_is_ok(st), "MoE load")
    call ft_workspace_init(ws, model%hp, st, n)
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, n, st)
    allocate (all_logits(model%hp%n_vocab, n))
    do pass = 1, 4
      ! Varied routes, then one repeated token that sends a whole tile to the same experts.
      ids = [(int(mod(17 * i + 3, 285), int32), i=1, n)]
      if (mod(pass, 2) == 0) ids = 21_int32
      det = pass > 2
      opt = .false.
      call ft_kv_cache_reset(kv)
      do i = 1, n
        call ft_forward_token_ref(model, kv, ws, ids(i), i - 1, st, use_opt=opt, use_par=.true., deterministic=det)
        call check(ft_is_ok(st), "single token")
        all_logits(:, i) = ws%logits
      end do
      want = ws%logits
      do i = 1, size(tiles)
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true., deterministic=det, tile_size=tiles(i))
        call check(ft_is_ok(st), "grouped prefill")
        call check(all(transfer(want, [0_int32]) == transfer(ws%logits, [0_int32])), "grouped experts bits")
      end do
      call ft_kv_cache_reset(kv)
      block
        real(real32) :: batch(model%hp%n_vocab, n)
        call ft_forward_batch_logits(model, kv, ws, ids, 0, batch, st, use_par=.true., deterministic=det)
        call check(ft_is_ok(st), "batch logits")
        call check(all(transfer(batch, [0_int32]) == transfer(all_logits, [0_int32])), "every position")
      end block
    end do
  end subroutine grouped_experts
end program test_memory
