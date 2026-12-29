!> Pure standard Fortran 2018 bounded in-memory KV prefix block pool (Issue #157).
!>
!> Shares preallocated fixed-size KV blocks across agent steps, team roles and MCP
!> calls in one process. Every block is keyed by a chained SHA-256 over the token
!> prefix and the full KV state ID (model digest, LoRA state, YaRN settings, cache
!> type and optional tenant salt), and every hit verifies exact token ID equality
!> before copying into the active contiguous KV cache.
!>
!> Zero C interop, zero OpenMP, zero heap allocation during hit/miss/eviction.
module ft_kv_pool
  use ft_kinds, only: int8, int16, int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_bytes, only: ft_safe_mul_i64
  use ft_sha256, only: ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update, &
                       ft_sha256_update_str, ft_sha256_final
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK, ft_kv_cache_t
  implicit none
  private

  public :: FT_KV_POOL_DEFAULT_BLOCK, FT_KV_POOL_MAX_BYTES
  public :: ft_kv_pool_stats_t, ft_kv_pool_meta_t, ft_kv_pool_t
  public :: ft_kv_pool_state_key, ft_kv_pool_init, ft_kv_pool_free, &
            ft_kv_pool_reset, ft_kv_pool_invalidate_state, &
            ft_kv_pool_restore, ft_kv_pool_store, ft_kv_pool_bytes

  integer, parameter :: FT_KV_POOL_DEFAULT_BLOCK = 64
  integer(int64), parameter :: FT_KV_POOL_MAX_BYTES = 2147483648_int64 !! 2 GiB safety cap

  type :: ft_kv_pool_stats_t
    integer(int64) :: lookups = 0_int64
    integer(int64) :: hits = 0_int64
    integer(int64) :: misses = 0_int64
    integer(int64) :: tokens_reused = 0_int64
    integer(int64) :: tokens_stored = 0_int64
    integer(int64) :: evictions = 0_int64
    integer(int64) :: invalidations = 0_int64
    integer(int64) :: resets = 0_int64
    integer(int64) :: pool_bytes = 0_int64
    integer :: blocks_used = 0
    integer :: max_blocks = 0
  end type ft_kv_pool_stats_t

  type :: ft_kv_pool_meta_t
    logical :: occupied = .false.
    integer :: n_tokens = 0
    integer :: start_pos0 = 0
    integer(int64) :: last_use = 0_int64
    character(len=64) :: state_id = ""
    character(len=64) :: chain_hash = ""
  end type ft_kv_pool_meta_t

  !> Bounded preallocated KV block pool for attention-only caches.
  type :: ft_kv_pool_t
    logical :: initialized = .false.
    integer(int32) :: kv_type = FT_KV_F32
    integer :: n_layers = 0
    integer :: n_kv_heads = 0
    integer :: d_h = 0
    integer :: n_q8_blocks = 0
    integer :: block_tokens = 0
    integer :: max_blocks = 0
    integer(int64) :: clock = 0_int64
    type(ft_kv_pool_stats_t) :: stats
    type(ft_kv_pool_meta_t), allocatable :: meta(:)
    integer(int32), allocatable :: tokens(:, :) !! (block_tokens, max_blocks)
    real(real32), allocatable :: k(:, :, :, :, :)
    real(real32), allocatable :: v(:, :, :, :, :)
    integer(int16), allocatable :: k_f16(:, :, :, :, :)
    integer(int16), allocatable :: v_f16(:, :, :, :, :)
    integer(int8), allocatable :: k_q8(:, :, :, :, :)
    integer(int8), allocatable :: v_q8(:, :, :, :, :)
    integer(int16), allocatable :: k_q8_sc(:, :, :, :, :)
    integer(int16), allocatable :: v_q8_sc(:, :, :, :, :)
  end type ft_kv_pool_t

contains

  pure function f32_hex(x) result(text)
    real(real32), intent(in) :: x
    character(len=8) :: text
    write (text, '(z8.8)') transfer(x, 1_int32)
  end function f32_hex

  !> Compute a 64-hex state key binding model digest, LoRA state, YaRN settings,
  !> KV cache type, and an optional per-caller tenant salt.
  pure subroutine ft_kv_pool_state_key(model_sha256, lora_state, yarn_scale, yarn_orig_ctx, &
                                       kv_type, state_id, tenant_salt)
    character(len=*), intent(in) :: model_sha256, lora_state
    real(real32), intent(in) :: yarn_scale
    integer, intent(in) :: yarn_orig_ctx
    integer(int32), intent(in) :: kv_type
    character(len=64), intent(out) :: state_id
    character(len=*), intent(in), optional :: tenant_salt
    type(ft_sha256_ctx_t) :: ctx
    character(len=64) :: num_buf

    call ft_sha256_init(ctx)
    call ft_sha256_update_str(ctx, "ft-kv-pool-state-v1|")
    call ft_sha256_update_str(ctx, trim(model_sha256))
    call ft_sha256_update_str(ctx, "|")
    call ft_sha256_update_str(ctx, trim(lora_state))
    call ft_sha256_update_str(ctx, "|")
    call ft_sha256_update_str(ctx, f32_hex(yarn_scale))
    write (num_buf, '(a,i0,a,i0,a)') "|", yarn_orig_ctx, "|", int(kv_type), "|"
    call ft_sha256_update_str(ctx, trim(num_buf))
    if (present(tenant_salt)) call ft_sha256_update_str(ctx, trim(tenant_salt))
    call ft_sha256_final(ctx, state_id)
  end subroutine ft_kv_pool_state_key

  !> Compute exact allocated payload bytes for an initialized pool.
  pure integer(int64) function ft_kv_pool_bytes(pool) result(nbytes)
    type(ft_kv_pool_t), intent(in) :: pool
    if (.not. pool%initialized) then
      nbytes = 0_int64
    else
      nbytes = pool%stats%pool_bytes
    end if
  end function ft_kv_pool_bytes

  !> Preallocate a bounded fixed-block KV prefix pool once.
  subroutine ft_kv_pool_init(pool, n_layers, n_kv_heads, d_h, kv_type, block_tokens, max_blocks, status)
    type(ft_kv_pool_t), intent(out) :: pool
    integer, intent(in) :: n_layers, n_kv_heads, d_h, block_tokens, max_blocks
    integer(int32), intent(in) :: kv_type
    type(ft_status_t), intent(out) :: status
    integer :: n_blk, astat
    integer(int64) :: head_bytes, layer_bytes, one_layer_blk, blk_bytes, total_bytes, tok_bytes
    logical :: ok

    if (kv_type /= FT_KV_F32 .and. kv_type /= FT_KV_F16 .and. kv_type /= FT_KV_Q8_0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV pool type must be FT_KV_F32, FT_KV_F16, or FT_KV_Q8_0")
      return
    end if
    if (n_layers <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0 .or. block_tokens <= 0 .or. max_blocks <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV pool dimensions, block size and capacity must be positive")
      return
    end if

    n_blk = 1 + (d_h - 1) / FT_KV_Q8_BLK
    if (kv_type == FT_KV_Q8_0) then
      head_bytes = 2_int64 * (int(d_h, int64) + 2_int64 * int(n_blk, int64))
    else if (kv_type == FT_KV_F16) then
      head_bytes = 4_int64 * int(d_h, int64)
    else
      head_bytes = 8_int64 * int(d_h, int64)
    end if
    call ft_safe_mul_i64(head_bytes, int(n_kv_heads, int64), layer_bytes, ok)
    if (ok) call ft_safe_mul_i64(layer_bytes, int(block_tokens, int64), one_layer_blk, ok)
    if (ok) call ft_safe_mul_i64(one_layer_blk, int(n_layers, int64), blk_bytes, ok)
    if (ok) call ft_safe_mul_i64(blk_bytes, int(max_blocks, int64), total_bytes, ok)
    tok_bytes = 4_int64 * int(block_tokens, int64) * int(max_blocks, int64)
    if (.not. ok .or. total_bytes > FT_KV_POOL_MAX_BYTES - tok_bytes) then
      status = ft_status_err(FT_ERR_LIMIT, "KV prefix pool exceeds safety byte limit")
      return
    end if
    total_bytes = total_bytes + tok_bytes

    allocate (pool%meta(max_blocks), pool%tokens(block_tokens, max_blocks), stat=astat)
    if (astat == 0) then
      if (kv_type == FT_KV_Q8_0) then
        allocate (pool%k_q8(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), &
                  pool%v_q8(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), &
                  pool%k_q8_sc(n_blk, n_kv_heads, block_tokens, n_layers, max_blocks), &
                  pool%v_q8_sc(n_blk, n_kv_heads, block_tokens, n_layers, max_blocks), stat=astat)
      else if (kv_type == FT_KV_F16) then
        allocate (pool%k_f16(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), &
                  pool%v_f16(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), stat=astat)
      else
        allocate (pool%k(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), &
                  pool%v(d_h, n_kv_heads, block_tokens, n_layers, max_blocks), stat=astat)
      end if
    end if
    if (astat /= 0) then
      call ft_kv_pool_free(pool)
      status = ft_status_err(FT_ERR_LIMIT, "unable to allocate KV prefix pool")
      return
    end if

    pool%tokens = 0_int32
    pool%initialized = .true.
    pool%kv_type = kv_type
    pool%n_layers = n_layers
    pool%n_kv_heads = n_kv_heads
    pool%d_h = d_h
    pool%n_q8_blocks = n_blk
    pool%block_tokens = block_tokens
    pool%max_blocks = max_blocks
    pool%clock = 0_int64
    pool%stats = ft_kv_pool_stats_t()
    pool%stats%pool_bytes = total_bytes
    pool%stats%max_blocks = max_blocks
    status = ft_status_ok()
  end subroutine ft_kv_pool_init

  subroutine ft_kv_pool_free(pool)
    type(ft_kv_pool_t), intent(inout) :: pool
    if (allocated(pool%meta)) deallocate (pool%meta)
    if (allocated(pool%tokens)) deallocate (pool%tokens)
    if (allocated(pool%k)) deallocate (pool%k)
    if (allocated(pool%v)) deallocate (pool%v)
    if (allocated(pool%k_f16)) deallocate (pool%k_f16)
    if (allocated(pool%v_f16)) deallocate (pool%v_f16)
    if (allocated(pool%k_q8)) deallocate (pool%k_q8)
    if (allocated(pool%v_q8)) deallocate (pool%v_q8)
    if (allocated(pool%k_q8_sc)) deallocate (pool%k_q8_sc)
    if (allocated(pool%v_q8_sc)) deallocate (pool%v_q8_sc)
    pool%initialized = .false.
    pool%stats%blocks_used = 0
    pool%stats%pool_bytes = 0_int64
  end subroutine ft_kv_pool_free

  !> Clear all cached blocks while keeping preallocated storage intact.
  subroutine ft_kv_pool_reset(pool)
    type(ft_kv_pool_t), intent(inout) :: pool
    integer :: i
    if (.not. pool%initialized) return
    do i = 1, pool%max_blocks
      if (pool%meta(i)%occupied) pool%stats%invalidations = pool%stats%invalidations + 1_int64
      pool%meta(i)%occupied = .false.
      pool%meta(i)%n_tokens = 0
      pool%meta(i)%start_pos0 = 0
      pool%meta(i)%last_use = 0_int64
      pool%meta(i)%state_id = ""
      pool%meta(i)%chain_hash = ""
    end do
    pool%stats%blocks_used = 0
    pool%stats%resets = pool%stats%resets + 1_int64
  end subroutine ft_kv_pool_reset

  !> Evict only blocks belonging to a specific state_id (for tenant or adapter reset).
  subroutine ft_kv_pool_invalidate_state(pool, state_id)
    type(ft_kv_pool_t), intent(inout) :: pool
    character(len=*), intent(in) :: state_id
    integer :: i
    if (.not. pool%initialized) return
    do i = 1, pool%max_blocks
      if (pool%meta(i)%occupied .and. pool%meta(i)%state_id == state_id) then
        pool%meta(i)%occupied = .false.
        pool%meta(i)%n_tokens = 0
        pool%meta(i)%state_id = ""
        pool%meta(i)%chain_hash = ""
        pool%stats%blocks_used = max(0, pool%stats%blocks_used - 1)
        pool%stats%invalidations = pool%stats%invalidations + 1_int64
      end if
    end do
  end subroutine ft_kv_pool_invalidate_state

  pure logical function pool_matches_kv(pool, kv) result(ok)
    type(ft_kv_pool_t), intent(in) :: pool
    type(ft_kv_cache_t), intent(in) :: kv
    ok = pool%initialized .and. &
         pool%kv_type == kv%kv_type .and. &
         pool%n_layers == kv%n_layers .and. &
         pool%n_kv_heads == kv%n_kv_heads .and. &
         pool%d_h == kv%d_h
  end function pool_matches_kv

  pure subroutine block_chain_hash(parent_hash, state_id, start_pos0, ids, nb, out_hash)
    character(len=64), intent(in) :: parent_hash, state_id
    integer, intent(in) :: start_pos0, nb
    integer(int32), contiguous, intent(in) :: ids(:)
    character(len=64), intent(out) :: out_hash
    type(ft_sha256_ctx_t) :: ctx
    integer(int8) :: buf(4)
    integer(int32) :: v, part
    integer :: i, j
    character(len=32) :: pbuf

    call ft_sha256_init(ctx)
    call ft_sha256_update_str(ctx, parent_hash)
    call ft_sha256_update_str(ctx, state_id)
    write (pbuf, '(a,i0,a,i0,a)') "|", start_pos0, "|", nb, "|"
    call ft_sha256_update_str(ctx, trim(pbuf))
    do i = 1, nb
      v = ids(i)
      do j = 0, 3
        part = ibits(v, 8 * j, 8)
        if (part > 127_int32) part = part - 256_int32
        buf(j + 1) = int(part, int8)
      end do
      call ft_sha256_update(ctx, buf, 4_int64)
    end do
    call ft_sha256_final(ctx, out_hash)
  end subroutine block_chain_hash

  pure integer function find_exact_slot(pool, state_id, start_pos0, c_hash, ids, nb) result(slot)
    type(ft_kv_pool_t), intent(in) :: pool
    character(len=64), intent(in) :: state_id, c_hash
    integer, intent(in) :: start_pos0, nb
    integer(int32), contiguous, intent(in) :: ids(:)
    integer :: s, i
    logical :: eq

    slot = 0
    do s = 1, pool%max_blocks
      if (.not. pool%meta(s)%occupied) cycle
      if (pool%meta(s)%start_pos0 /= start_pos0 .or. pool%meta(s)%n_tokens /= nb) cycle
      if (pool%meta(s)%state_id /= state_id) cycle
      if (pool%meta(s)%chain_hash /= c_hash) cycle
      eq = .true.
      do i = 1, nb
        if (pool%tokens(i, s) /= ids(i)) then
          eq = .false.
          exit
        end if
      end do
      if (eq) then
        slot = s
        return
      end if
    end do
  end function find_exact_slot

  subroutine copy_block_to_kv(pool, slot, kv, pos0, nb)
    type(ft_kv_pool_t), intent(in) :: pool
    integer, intent(in) :: slot, pos0, nb
    type(ft_kv_cache_t), intent(inout) :: kv
    integer :: l

    if (pool%kv_type == FT_KV_Q8_0) then
      do l = 1, pool%n_layers
        kv%k_q8(:, :, pos0 + 1:pos0 + nb, l) = pool%k_q8(:, :, 1:nb, l, slot)
        kv%v_q8(:, :, pos0 + 1:pos0 + nb, l) = pool%v_q8(:, :, 1:nb, l, slot)
        kv%k_q8_sc(:, :, pos0 + 1:pos0 + nb, l) = pool%k_q8_sc(:, :, 1:nb, l, slot)
        kv%v_q8_sc(:, :, pos0 + 1:pos0 + nb, l) = pool%v_q8_sc(:, :, 1:nb, l, slot)
      end do
    else if (pool%kv_type == FT_KV_F16) then
      do l = 1, pool%n_layers
        kv%k_f16(:, :, pos0 + 1:pos0 + nb, l) = pool%k_f16(:, :, 1:nb, l, slot)
        kv%v_f16(:, :, pos0 + 1:pos0 + nb, l) = pool%v_f16(:, :, 1:nb, l, slot)
      end do
    else
      do l = 1, pool%n_layers
        kv%k(:, :, pos0 + 1:pos0 + nb, l) = pool%k(:, :, 1:nb, l, slot)
        kv%v(:, :, pos0 + 1:pos0 + nb, l) = pool%v(:, :, 1:nb, l, slot)
      end do
    end if
  end subroutine copy_block_to_kv

  subroutine copy_kv_to_block(kv, pos0, nb, pool, slot)
    type(ft_kv_cache_t), intent(in) :: kv
    integer, intent(in) :: pos0, nb, slot
    type(ft_kv_pool_t), intent(inout) :: pool
    integer :: l

    if (pool%kv_type == FT_KV_Q8_0) then
      do l = 1, pool%n_layers
        pool%k_q8(:, :, 1:nb, l, slot) = kv%k_q8(:, :, pos0 + 1:pos0 + nb, l)
        pool%v_q8(:, :, 1:nb, l, slot) = kv%v_q8(:, :, pos0 + 1:pos0 + nb, l)
        pool%k_q8_sc(:, :, 1:nb, l, slot) = kv%k_q8_sc(:, :, pos0 + 1:pos0 + nb, l)
        pool%v_q8_sc(:, :, 1:nb, l, slot) = kv%v_q8_sc(:, :, pos0 + 1:pos0 + nb, l)
      end do
    else if (pool%kv_type == FT_KV_F16) then
      do l = 1, pool%n_layers
        pool%k_f16(:, :, 1:nb, l, slot) = kv%k_f16(:, :, pos0 + 1:pos0 + nb, l)
        pool%v_f16(:, :, 1:nb, l, slot) = kv%v_f16(:, :, pos0 + 1:pos0 + nb, l)
      end do
    else
      do l = 1, pool%n_layers
        pool%k(:, :, 1:nb, l, slot) = kv%k(:, :, pos0 + 1:pos0 + nb, l)
        pool%v(:, :, 1:nb, l, slot) = kv%v(:, :, pos0 + 1:pos0 + nb, l)
      end do
    end if
  end subroutine copy_kv_to_block

  !> Restore the longest exact matching block-aligned prefix from pool into kv.
  !> Stops strictly before the final prompt token so at least one token is forwarded
  !> to produce logits. Recurrent/linear-attention caches safely return 0.
  subroutine ft_kv_pool_restore(pool, kv, prompt_ids, state_id, matched_tokens, status)
    type(ft_kv_pool_t), intent(inout) :: pool
    type(ft_kv_cache_t), intent(inout) :: kv
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    character(len=64), intent(in) :: state_id
    integer, intent(out) :: matched_tokens
    type(ft_status_t), intent(out) :: status
    integer :: limit, pos0, nb, slot
    character(len=64) :: parent_hash, cur_hash

    matched_tokens = 0
    if (.not. pool_matches_kv(pool, kv)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV pool shape or type does not match active KV cache")
      return
    end if
    pool%stats%lookups = pool%stats%lookups + 1_int64
    if (allocated(kv%recurrent) .or. size(prompt_ids) <= 1) then
      pool%stats%misses = pool%stats%misses + 1_int64
      kv%n_used = 0
      status = ft_status_ok()
      return
    end if

    limit = min(size(prompt_ids) - 1, kv%n_ctx - 1)
    nb = pool%block_tokens
    parent_hash = repeat("0", 64)
    pos0 = 0
    do while (pos0 + nb <= limit)
      call block_chain_hash(parent_hash, state_id, pos0, prompt_ids(pos0 + 1:pos0 + nb), nb, cur_hash)
      slot = find_exact_slot(pool, state_id, pos0, cur_hash, prompt_ids(pos0 + 1:pos0 + nb), nb)
      if (slot == 0) exit
      call copy_block_to_kv(pool, slot, kv, pos0, nb)
      pool%clock = pool%clock + 1_int64
      pool%meta(slot)%last_use = pool%clock
      matched_tokens = pos0 + nb
      parent_hash = cur_hash
      pos0 = pos0 + nb
    end do

    kv%n_used = matched_tokens
    if (matched_tokens > 0) then
      pool%stats%hits = pool%stats%hits + 1_int64
      pool%stats%tokens_reused = pool%stats%tokens_reused + int(matched_tokens, int64)
    else
      pool%stats%misses = pool%stats%misses + 1_int64
    end if
    status = ft_status_ok()
  end subroutine ft_kv_pool_restore

  !> Store all full block-aligned prefixes from kv (up to min(size(token_ids), kv%n_used))
  !> into the bounded pool using deterministic LRU eviction.
  subroutine ft_kv_pool_store(pool, kv, token_ids, state_id, n_stored, status)
    type(ft_kv_pool_t), intent(inout) :: pool
    type(ft_kv_cache_t), intent(in) :: kv
    integer(int32), contiguous, intent(in) :: token_ids(:)
    character(len=64), intent(in) :: state_id
    integer, intent(out) :: n_stored
    type(ft_status_t), intent(out) :: status
    integer :: limit, pos0, nb, slot, s, victim
    integer(int64) :: oldest
    character(len=64) :: parent_hash, cur_hash

    n_stored = 0
    if (.not. pool_matches_kv(pool, kv)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV pool shape or type does not match active KV cache")
      return
    end if
    if (allocated(kv%recurrent)) then
      status = ft_status_ok()
      return
    end if

    limit = min(size(token_ids), kv%n_used)
    nb = pool%block_tokens
    parent_hash = repeat("0", 64)
    pos0 = 0
    do while (pos0 + nb <= limit)
      call block_chain_hash(parent_hash, state_id, pos0, token_ids(pos0 + 1:pos0 + nb), nb, cur_hash)
      slot = find_exact_slot(pool, state_id, pos0, cur_hash, token_ids(pos0 + 1:pos0 + nb), nb)
      if (slot > 0) then
        pool%clock = pool%clock + 1_int64
        pool%meta(slot)%last_use = pool%clock
      else
        victim = 0
        do s = 1, pool%max_blocks
          if (.not. pool%meta(s)%occupied) then
            victim = s
            exit
          end if
        end do
        if (victim == 0) then
          victim = 1
          oldest = pool%meta(1)%last_use
          do s = 2, pool%max_blocks
            if (pool%meta(s)%last_use < oldest) then
              oldest = pool%meta(s)%last_use
              victim = s
            end if
          end do
          pool%stats%evictions = pool%stats%evictions + 1_int64
        else
          pool%stats%blocks_used = pool%stats%blocks_used + 1
        end if
        call copy_kv_to_block(kv, pos0, nb, pool, victim)
        pool%tokens(1:nb, victim) = token_ids(pos0 + 1:pos0 + nb)
        pool%clock = pool%clock + 1_int64
        pool%meta(victim)%occupied = .true.
        pool%meta(victim)%n_tokens = nb
        pool%meta(victim)%start_pos0 = pos0
        pool%meta(victim)%last_use = pool%clock
        pool%meta(victim)%state_id = state_id
        pool%meta(victim)%chain_hash = cur_hash
        n_stored = n_stored + nb
        pool%stats%tokens_stored = pool%stats%tokens_stored + int(nb, int64)
      end if
      parent_hash = cur_hash
      pos0 = pos0 + nb
    end do
    status = ft_status_ok()
  end subroutine ft_kv_pool_store

end module ft_kv_pool
