!> Array memory needed for one inference session, computed before allocation.
!> Totals cover array payloads owned by the engine. Tokenizer tables, allocator
!> overhead, code and the compiler runtime are extra, so leave headroom and treat
!> resident memory as an observation rather than a guarantee.
module ft_memory
  use ft_kinds, only: int32, int64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_quant_ref, only: FT_QK8_0
  use ft_kquants_ref, only: FT_QK_K
  use ft_kernels_par, only: FT_PREFILL_TBLK
  use ft_deltanet, only: ft_delta_work_bytes
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0
  use ft_experts, only: ft_expert_cache_min_bytes, ft_expert_cache_max_bytes
  use ft_model, only: ft_hparams_t, ft_model_t, ft_workspace_bytes, ft_model_cache_bytes
  implicit none
  private

  public :: ft_memory_plan_t, ft_memory_plan, ft_prefill_bytes

  type :: ft_memory_plan_t
    integer(int64) :: weights = 0_int64
    integer(int64) :: experts = 0_int64 ! cache for experts read on demand
    integer(int64) :: load_copy = 0_int64
    integer(int64) :: kv = 0_int64
    integer(int64) :: workspace = 0_int64
    integer(int64) :: prefill = 0_int64
    integer(int64) :: steady = 0_int64 ! weights + experts + kv + workspace
    integer(int64) :: peak = 0_int64   ! steady or load, whichever is larger
  end type ft_memory_plan_t

contains

  !> Scratch held during one batched prefill of n_prompt tokens ending at
  !> position n_end. Released before decoding starts. Set all_logits when every
  !> position is scored, as speculative checks and ft_forward_batch_logits do.
  pure integer(int64) function ft_prefill_bytes(hp, n_prompt, n_end, all_logits) result(nbytes)
    type(ft_hparams_t), intent(in) :: hp
    integer, intent(in) :: n_prompt, n_end
    logical, intent(in), optional :: all_logits
    integer(int64) :: d, f, q, kv, dim, fe, k, tile, per_col

    nbytes = 0_int64
    if (n_prompt < 2) return
    tile = int(min(n_prompt, FT_PREFILL_TBLK), int64)
    d = int(hp%n_embd, int64)
    f = int(hp%n_ff, int64)
    q = int(hp%n_heads, int64) * int(hp%d_head, int64)
    kv = int(hp%n_kv_heads, int64) * int(hp%d_head, int64)
    dim = max(d, f, q)
    if (hp%n_recurrent > 0) dim = max(dim, int(hp%delta%d, int64) * int(hp%delta%heads, int64))
    per_col = 4_int64 * (3_int64 * d + 2_int64 * q + 2_int64 * kv + 3_int64 * f + &
                         2_int64 * int(max(1, hp%n_rot / 2), int64))
    per_col = per_col + 3_int64 * dim + 4_int64 * blocks(dim, FT_QK8_0) + 68_int64 * blocks(dim, FT_QK_K)
    per_col = per_col + 4_int64 * int(max(1, n_end), int64) * int(hp%n_heads, int64)
    if (hp%n_experts > 0) then
      fe = int(max(hp%n_ff_exp, hp%n_ff_shexp), int64)
      k = int(hp%n_experts_used, int64)
      dim = max(d, fe)
      per_col = per_col + 8_int64 * k + 8_int64 + 4_int64 * (2_int64 * d + 3_int64 * fe + d * k)
      per_col = per_col + blocks(dim, FT_QK8_0) * (4_int64 + FT_QK8_0) + &
                blocks(dim, FT_QK_K) * (68_int64 + 2 * FT_QK_K)
    end if
    if (present(all_logits)) then
      if (all_logits) per_col = per_col + 4_int64 * int(hp%n_vocab, int64)
    end if
    if (hp%gated_attention) per_col = per_col + 12_int64 * q
    ! A batched quantized kernel packs active tokens into contiguous int16
    ! panels (bounded to 384 KiB) plus token-major scales and group sums for
    ! up to 32 tokens rounded up to 8.
    dim = max(d, f, q)
    if (hp%n_experts > 0) dim = max(dim, int(max(hp%n_ff_exp, hp%n_ff_shexp), int64))
    if (hp%n_recurrent > 0) dim = max(dim, int(hp%delta%d, int64) * int(hp%delta%heads, int64))
    nbytes = tile * per_col + 8_int64 * ((min(tile, 32_int64) + 7_int64) / 8_int64) * 36_int64 * blocks(dim, FT_QK_K) + &
             2_int64 * min(dim * min(tile, 32_int64), 196608_int64)
    if (hp%n_recurrent > 0) nbytes = nbytes + ft_delta_work_bytes(hp%delta, int(tile))
  end function ft_prefill_bytes

  pure integer(int64) function blocks(n, width) result(count)
    integer(int64), intent(in) :: n
    integer, intent(in) :: width

    count = max(1_int64, (n + int(width, int64) - 1_int64) / int(width, int64))
  end function blocks

  !> Plan a session from a loaded or header_only model. With budget present an
  !> impossible request returns FT_ERR_LIMIT and still fills the plan. Pass the
  !> cache budget as expert_cache to plan for experts read on demand.
  subroutine ft_memory_plan(model, n_ctx, kv_type, plan, status, n_prompt, budget, all_logits, expert_cache)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: n_ctx
    integer(int32), intent(in) :: kv_type
    type(ft_memory_plan_t), intent(out) :: plan
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: n_prompt
    integer(int64), intent(in), optional :: budget
    logical, intent(in), optional :: all_logits
    integer(int64), intent(in), optional :: expert_cache
    integer :: prompt

    prompt = n_ctx
    if (present(n_prompt)) prompt = n_prompt
    plan%workspace = ft_workspace_bytes(model%hp, n_ctx)
    if (plan%workspace < 0_int64 .or. n_ctx > model%hp%n_ctx .or. model%hp%n_layers <= 0 .or. &
        prompt < 1 .or. prompt > n_ctx .or. &
        (kv_type /= FT_KV_F32 .and. kv_type /= FT_KV_F16 .and. kv_type /= FT_KV_Q8_0)) then
      plan = ft_memory_plan_t()
      status = ft_status_err(FT_ERR_INVALID_ARG, "memory plan needs a model header, valid context and prompt")
      return
    end if
    plan%kv = ft_model_cache_bytes(model%hp, n_ctx, kv_type)
    plan%weights = model%weight_bytes + model%lora_bytes
    if (present(expert_cache)) then
      if (expert_cache < 0_int64 .or. model%expert_bytes <= 0_int64) then
        plan = ft_memory_plan_t()
        status = ft_status_err(FT_ERR_INVALID_ARG, "memory plan needs a model with experts and a valid cache size")
        return
      end if
      plan%weights = plan%weights - model%expert_bytes
      plan%experts = expert_cache
      ! A header alone does not give the cache's limits, so then the whole
      ! budget counts.
      if (model%experts%largest > 0_int64) then
        if (expert_cache < ft_expert_cache_min_bytes(model%experts)) then
          plan = ft_memory_plan_t()
          status = ft_status_err(FT_ERR_LIMIT, "expert cache budget is too small for one token")
          return
        end if
        plan%experts = min(expert_cache, ft_expert_cache_max_bytes(model%experts))
      end if
    end if
    plan%load_copy = model%load_copy_bytes
    plan%prefill = ft_prefill_bytes(model%hp, prompt, n_ctx, all_logits)
    plan%steady = plan%weights + plan%experts + plan%kv + plan%workspace
    plan%peak = max(plan%steady + plan%prefill, plan%weights + plan%load_copy)
    status = ft_status_ok()
    if (present(budget)) then
      if (plan%peak > budget) status = ft_status_err(FT_ERR_LIMIT, "session exceeds the memory budget")
    end if
  end subroutine ft_memory_plan

end module ft_memory
