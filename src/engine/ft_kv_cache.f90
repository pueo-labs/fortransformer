!> Wave 3/6 KV cache supporting F32 and binary16 (F16) storage (Kernel K10).
!> Layout: (d_h, n_kv_heads, n_ctx, n_layers), position slowest inside each layer.
!> F16 KV cache stores raw 16-bit IEEE-754 binary16 patterns in int16 for exact
!> 2x memory savings. Allocated once at init; overflow returns FT_ERR_LIMIT.
module ft_kv_cache
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int16, int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_IO, FT_ERR_FORMAT
  use ft_bytes, only: ft_safe_mul_i64
  use ft_f16, only: ft_f32_to_f16_bits, ft_f16_init_lut
  use ft_deltanet, only: ft_delta_shape_t
  use ft_pqc_hash, only: ft_keccak_ctx_t, ft_keccak_init, ft_keccak_absorb, &
                         ft_keccak_absorb_str, ft_keccak_squeeze
  implicit none
  private

  public :: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK, FT_RECURRENT_MAX_SNAPS
  public :: ft_kv_cache_t, ft_recurrent_t
  public :: ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
            ft_kv_cache_store, ft_kv_cache_bytes, &
            ft_kv_cache_add_recurrent, ft_recurrent_bytes, ft_kv_cache_mark, &
            ft_kv_cache_unmark, ft_kv_cache_has_mark, ft_kv_cache_snap_count, &
            ft_kv_cache_rewind, &
            ft_kv_cache_save, ft_kv_cache_load, &
            ft_kv_radix_key, ft_kv_radix_save, ft_kv_radix_load_longest

  integer(int32), parameter :: FT_KV_F32  = 0_int32
  integer(int32), parameter :: FT_KV_F16  = 1_int32
  integer(int32), parameter :: FT_KV_Q8_0 = 2_int32
  integer,        parameter :: FT_KV_Q8_BLK = 32
  integer,        parameter :: FT_RECURRENT_MAX_SNAPS = 8

  ! FTKV0001 has eight magic bytes, seven int32 fields and 64 digest bytes.
  integer(int64), parameter :: FT_KV_HEADER_BYTES = 100_int64

  ! FTKV0002 is FTKV0001 with the recurrent state after the KV rows: six int32
  ! fields (layers, width, heads, channels, history, marked position), the
  ! state, and the state at the mark unless the marked position is -1.
  integer(int64), parameter :: FT_KV_STATE_HEADER_BYTES = 24_int64

  ! Safety cap: 8 GiB for a single KV cache allocation
  integer(int64), parameter :: FT_KV_MAX_BYTES = 8589934592_int64

  !> State of one linear attention layer. Its size does not grow with the text.
  type :: ft_recurrent_t
    real(real32), allocatable :: s(:, :, :) ! (value, key, head)
    real(real32), allocatable :: hist(:, :) ! (channel, kernel - 1), oldest first
  end type ft_recurrent_t

  type :: ft_kv_cache_t
    integer(int32) :: kv_type = FT_KV_F32
    integer :: n_layers = 0
    integer :: n_kv_heads = 0
    integer :: d_h = 0
    integer :: n_q8_blocks = 0
    integer :: n_ctx = 0
    integer :: n_used = 0
    real(real32), allocatable :: k(:, :, :, :)
    real(real32), allocatable :: v(:, :, :, :)
    integer(int16), allocatable :: k_f16(:, :, :, :)
    integer(int16), allocatable :: v_f16(:, :, :, :)
    integer(int8), allocatable :: k_q8(:, :, :, :)
    integer(int8), allocatable :: v_q8(:, :, :, :)
    integer(int16), allocatable :: k_q8_sc(:, :, :, :)
    integer(int16), allocatable :: v_q8_sc(:, :, :, :)
    ! Models with linear attention layers. K and V rows can be dropped to go
    ! back, but this state has absorbed every token and cannot. n_seen counts
    ! those tokens, or is -1 after a step that failed part way. Up to
    ! FT_RECURRENT_MAX_SNAPS copies are kept at earlier positions (n_marked is
    ! the latest saved position, or -1 when none are saved).
    integer :: n_seen = 0
    integer :: n_marked = -1
    integer :: n_snaps = 0
    integer :: snap_pos(FT_RECURRENT_MAX_SNAPS)
    type(ft_recurrent_t), allocatable :: recurrent(:), snaps(:, :)
  end type ft_kv_cache_t

contains

  pure integer(int16) function u16_to_i16(u) result(res)
    integer(int32), intent(in) :: u

    if (u >= 32768_int32) then
      res = int(u - 65536_int32, int16)
    else
      res = int(u, int16)
    end if
  end function u16_to_i16

  !> Bytes for the live state of n linear attention layers plus all preallocated snapshots.
  pure integer(int64) function ft_recurrent_bytes(n, shape) result(nbytes)
    integer, intent(in) :: n
    type(ft_delta_shape_t), intent(in) :: shape
    integer(int64) :: d

    d = int(shape%d, int64)
    nbytes = d * d * int(shape%heads, int64) + &
             d * int(2 * shape%key_heads + shape%heads, int64) * int(max(0, shape%kernel - 1), int64)
    nbytes = 4_int64 * int(1 + FT_RECURRENT_MAX_SNAPS, int64) * nbytes * int(n, int64)
  end function ft_recurrent_bytes

  !> Give the cache room for n linear attention layers and FT_RECURRENT_MAX_SNAPS snapshots.
  subroutine ft_kv_cache_add_recurrent(cache, n, shape, status)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer, intent(in) :: n
    type(ft_delta_shape_t), intent(in) :: shape
    type(ft_status_t), intent(out) :: status
    integer :: l, s, channels, astat

    if (n < 1 .or. shape%d < 1 .or. shape%heads < 1 .or. shape%key_heads < 1 .or. shape%kernel < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "recurrent state needs positive sizes")
      return
    end if
    if (ft_recurrent_bytes(n, shape) > FT_KV_MAX_BYTES) then
      status = ft_status_err(FT_ERR_LIMIT, "recurrent state exceeds safety byte limit")
      return
    end if
    channels = shape%d * (2 * shape%key_heads + shape%heads)
    allocate (cache%recurrent(n), cache%snaps(n, FT_RECURRENT_MAX_SNAPS), stat=astat)
    do l = 1, n
      if (astat == 0) allocate (cache%recurrent(l)%s(shape%d, shape%d, shape%heads), &
                                cache%recurrent(l)%hist(channels, shape%kernel - 1), stat=astat)
      do s = 1, FT_RECURRENT_MAX_SNAPS
        if (astat == 0) allocate (cache%snaps(l, s)%s(shape%d, shape%d, shape%heads), &
                                  cache%snaps(l, s)%hist(channels, shape%kernel - 1), stat=astat)
      end do
    end do
    if (astat /= 0) then
      call ft_kv_cache_free(cache)
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the recurrent state")
      return
    end if
    call clear_recurrent(cache)
    status = ft_status_ok()
  end subroutine ft_kv_cache_add_recurrent

  subroutine clear_recurrent(cache)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer :: l

    cache%n_seen = 0
    cache%n_marked = -1
    cache%n_snaps = 0
    cache%snap_pos = -1
    if (.not. allocated(cache%recurrent)) return
    do l = 1, size(cache%recurrent)
      cache%recurrent(l)%s = 0.0_real32
      cache%recurrent(l)%hist = 0.0_real32
    end do
  end subroutine clear_recurrent

  pure subroutine sync_snap_summary(cache)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer :: s, cnt, latest

    cnt = 0
    latest = -1
    do s = 1, FT_RECURRENT_MAX_SNAPS
      if (cache%snap_pos(s) >= 0) then
        cnt = cnt + 1
        if (cache%snap_pos(s) > latest) latest = cache%snap_pos(s)
      end if
    end do
    cache%n_snaps = cnt
    cache%n_marked = latest
  end subroutine sync_snap_summary

  !> Find slot holding the exact position pos, or 0 if not stored.
  pure integer function find_exact_snap(cache, pos) result(slot)
    type(ft_kv_cache_t), intent(in) :: cache
    integer, intent(in) :: pos
    integer :: s

    slot = 0
    if (pos < 0) return
    do s = 1, FT_RECURRENT_MAX_SNAPS
      if (cache%snap_pos(s) == pos) then
        slot = s
        return
      end if
    end do
  end function find_exact_snap

  !> Find slot with the largest saved position <= limit, or 0 if none.
  pure integer function find_latest_snap(cache, limit) result(slot)
    type(ft_kv_cache_t), intent(in) :: cache
    integer, intent(in) :: limit
    integer :: s, best_pos

    slot = 0
    best_pos = -1
    do s = 1, FT_RECURRENT_MAX_SNAPS
      if (cache%snap_pos(s) >= 0 .and. cache%snap_pos(s) <= limit) then
        if (cache%snap_pos(s) > best_pos) then
          best_pos = cache%snap_pos(s)
          slot = s
        end if
      end if
    end do
  end function find_latest_snap

  !> True when an exact recurrent snapshot is stored at pos.
  pure logical function ft_kv_cache_has_mark(cache, pos) result(yes)
    type(ft_kv_cache_t), intent(in) :: cache
    integer, intent(in) :: pos

    yes = allocated(cache%recurrent) .and. find_exact_snap(cache, pos) > 0
  end function ft_kv_cache_has_mark

  !> Number of occupied in-memory recurrent snapshots.
  pure integer function ft_kv_cache_snap_count(cache) result(cnt)
    type(ft_kv_cache_t), intent(in) :: cache

    cnt = cache%n_snaps
  end function ft_kv_cache_snap_count

  !> Remove a saved recurrent snapshot at exact position pos if present.
  subroutine ft_kv_cache_unmark(cache, pos)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer, intent(in) :: pos
    integer :: s

    if (.not. allocated(cache%recurrent)) return
    s = find_exact_snap(cache, pos)
    if (s > 0) then
      cache%snap_pos(s) = -1
      call sync_snap_summary(cache)
    end if
  end subroutine ft_kv_cache_unmark

  !> Choose which physical slot to overwrite when all FT_RECURRENT_MAX_SNAPS
  !> slots are full and new_pos is being inserted. Minimizes the resulting gap
  !> between neighbors (breaking ties toward older slots so recent tile ends
  !> stay dense and long histories remain evenly covered).
  pure integer function pick_evict_slot(snap_pos, new_pos) result(victim)
    integer, intent(in) :: snap_pos(FT_RECURRENT_MAX_SNAPS), new_pos
    integer :: p(FT_RECURRENT_MAX_SNAPS + 1), sl(FT_RECURRENT_MAX_SNAPS + 1)
    integer :: i, j, key_p, key_s, left_p, gap, best_gap

    do i = 1, FT_RECURRENT_MAX_SNAPS
      p(i) = snap_pos(i)
      sl(i) = i
    end do
    p(FT_RECURRENT_MAX_SNAPS + 1) = new_pos
    sl(FT_RECURRENT_MAX_SNAPS + 1) = 0

    do i = 2, FT_RECURRENT_MAX_SNAPS + 1
      key_p = p(i)
      key_s = sl(i)
      j = i - 1
      do while (j >= 1)
        if (p(j) <= key_p) exit
        p(j + 1) = p(j)
        sl(j + 1) = sl(j)
        j = j - 1
      end do
      p(j + 1) = key_p
      sl(j + 1) = key_s
    end do

    victim = 1
    best_gap = huge(1)
    do i = 1, FT_RECURRENT_MAX_SNAPS + 1
      if (sl(i) == 0) cycle
      if (i == 1) then
        left_p = 0
      else
        left_p = p(max(1, i - 1))
      end if
      if (i <= FT_RECURRENT_MAX_SNAPS) then
        gap = p(min(FT_RECURRENT_MAX_SNAPS + 1, i + 1)) - left_p
      else
        gap = p(i) - left_p
      end if
      if (gap < best_gap) then
        best_gap = gap
        victim = sl(i)
      end if
    end do
  end function pick_evict_slot

  !> Remember the present position in the bounded snapshot bank, so that
  !> ft_kv_cache_rewind can return to it later. A cache without recurrent state
  !> can go back anywhere and needs no mark.
  subroutine ft_kv_cache_mark(cache)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer :: l, s, target_slot

    if (.not. allocated(cache%recurrent) .or. cache%n_seen < 0) return
    target_slot = find_exact_snap(cache, cache%n_seen)
    if (target_slot == 0) then
      do s = 1, FT_RECURRENT_MAX_SNAPS
        if (cache%snap_pos(s) < 0) then
          target_slot = s
          exit
        end if
      end do
    end if
    if (target_slot == 0) target_slot = pick_evict_slot(cache%snap_pos, cache%n_seen)
    do l = 1, size(cache%recurrent)
      cache%snaps(l, target_slot)%s = cache%recurrent(l)%s
      cache%snaps(l, target_slot)%hist = cache%recurrent(l)%hist
    end do
    cache%snap_pos(target_slot) = cache%n_seen
    call sync_snap_summary(cache)
  end subroutine ft_kv_cache_mark

  !> Go back to at most n tokens and return how many are kept. Without recurrent
  !> state that is n. With it, it is the present position, the latest saved
  !> snapshot not past n, or 0. Snapshots past kept are dropped while earlier
  !> ones remain available. Continue from the returned count.
  subroutine ft_kv_cache_rewind(cache, n, kept)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer, intent(in) :: n
    integer, intent(out) :: kept
    integer :: l, s, best

    kept = max(0, min(n, cache%n_used))
    if (allocated(cache%recurrent)) then
      if (cache%n_seen >= 0 .and. cache%n_seen <= kept) then
        kept = cache%n_seen
      else
        best = find_latest_snap(cache, kept)
        if (best > 0) then
          kept = cache%snap_pos(best)
          do l = 1, size(cache%recurrent)
            cache%recurrent(l)%s = cache%snaps(l, best)%s
            cache%recurrent(l)%hist = cache%snaps(l, best)%hist
          end do
          cache%n_seen = kept
        else
          kept = 0
          call clear_recurrent(cache)
        end if
      end if
      do s = 1, FT_RECURRENT_MAX_SNAPS
        if (cache%snap_pos(s) > kept) cache%snap_pos(s) = -1
      end do
      call sync_snap_summary(cache)
    end if
    cache%n_used = kept
  end subroutine ft_kv_cache_rewind

  !> The latest position up to n that this cache can continue from, or 0.
  pure integer function resumable(cache, n) result(at)
    type(ft_kv_cache_t), intent(in) :: cache
    integer, intent(in) :: n
    integer :: best

    at = max(0, min(n, cache%n_used))
    if (.not. allocated(cache%recurrent)) return
    if (cache%n_seen >= 0 .and. cache%n_seen <= at) then
      at = cache%n_seen
    else
      best = find_latest_snap(cache, at)
      if (best > 0) then
        at = cache%snap_pos(best)
      else
        at = 0
      end if
    end if
  end function resumable

  !> Return allocated KV cache payload size in bytes (both K and V), with any
  !> recurrent state and preallocated snapshots.
  pure integer(int64) function ft_kv_cache_bytes(cache) result(nbytes)
    type(ft_kv_cache_t), intent(in) :: cache
    integer(int64) :: bpe, head_tok_bytes, n_blk, fixed
    integer :: l

    fixed = 0_int64
    if (allocated(cache%recurrent)) then
      do l = 1, size(cache%recurrent)
        fixed = fixed + 4_int64 * int(1 + FT_RECURRENT_MAX_SNAPS, int64) * &
                (size(cache%recurrent(l)%s, kind=int64) + size(cache%recurrent(l)%hist, kind=int64))
      end do
    end if
    if (cache%n_layers <= 0 .or. cache%n_kv_heads <= 0 .or. &
        cache%d_h <= 0 .or. cache%n_ctx <= 0) then
      nbytes = 0_int64
      return
    end if
    if (cache%kv_type == FT_KV_Q8_0) then
      n_blk = 1_int64 + (int(cache%d_h,int64)-1_int64) / FT_KV_Q8_BLK
      head_tok_bytes = 2_int64 * (int(cache%d_h, int64) + 2_int64 * n_blk)
      nbytes = head_tok_bytes * int(cache%n_kv_heads, int64) * &
               int(cache%n_ctx, int64) * int(cache%n_layers, int64) + fixed
      return
    else if (cache%kv_type == FT_KV_F16) then
      bpe = 2_int64
    else
      bpe = 4_int64
    end if
    nbytes = 2_int64 * bpe * int(cache%d_h, int64) * int(cache%n_kv_heads, int64) * &
             int(cache%n_ctx, int64) * int(cache%n_layers, int64) + fixed
  end function ft_kv_cache_bytes

  subroutine ft_kv_cache_init(cache, n_layers, n_kv_heads, d_h, n_ctx, status, kv_type)
    type(ft_kv_cache_t), intent(out) :: cache
    integer, intent(in) :: n_layers, n_kv_heads, d_h, n_ctx
    type(ft_status_t), intent(out) :: status
    integer(int32), intent(in), optional :: kv_type
    integer(int32) :: ktype
    integer(int64) :: elems, next_elems, total_bytes, pair_bytes, head_tok_bytes
    integer :: n_blk, astat
    logical :: ok

    ktype = FT_KV_F32
    if (present(kv_type)) ktype = kv_type
    if (ktype /= FT_KV_F32 .and. ktype /= FT_KV_F16 .and. ktype /= FT_KV_Q8_0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache type must be FT_KV_F32, FT_KV_F16, or FT_KV_Q8_0")
      return
    end if
    if (n_layers <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache dimensions must be positive")
      return
    end if

    n_blk = 1 + (d_h - 1) / FT_KV_Q8_BLK
    if (ktype == FT_KV_Q8_0) then
      head_tok_bytes = 2_int64 * (int(d_h, int64) + 2_int64 * int(n_blk, int64))
      call ft_safe_mul_i64(head_tok_bytes, int(n_kv_heads, int64), elems, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache size overflow")
        return
      end if
      call ft_safe_mul_i64(elems, int(n_ctx, int64), next_elems, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache size overflow")
        return
      end if
      call ft_safe_mul_i64(next_elems, int(n_layers, int64), total_bytes, ok)
      if (.not. ok .or. total_bytes > FT_KV_MAX_BYTES) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache exceeds safety byte limit")
        return
      end if
    else
      call ft_safe_mul_i64(int(d_h, int64), int(n_kv_heads, int64), elems, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache size overflow")
        return
      end if
      call ft_safe_mul_i64(elems, int(n_ctx, int64), next_elems, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache size overflow")
        return
      end if
      elems = next_elems
      call ft_safe_mul_i64(elems, int(n_layers, int64), next_elems, ok)
      if (.not. ok) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache size overflow")
        return
      end if

      if (ktype == FT_KV_F16) then
        pair_bytes = 4_int64 ! 2 bytes K + 2 bytes V
      else
        pair_bytes = 8_int64 ! 4 bytes K + 4 bytes V
      end if
      call ft_safe_mul_i64(next_elems, pair_bytes, total_bytes, ok)
      if (.not. ok .or. total_bytes > FT_KV_MAX_BYTES) then
        status = ft_status_err(FT_ERR_LIMIT, "KV cache exceeds safety byte limit")
        return
      end if
    end if

    if (ktype == FT_KV_Q8_0) then
      call ft_f16_init_lut()
      allocate (cache%k_q8(d_h, n_kv_heads, n_ctx, n_layers), cache%v_q8(d_h, n_kv_heads, n_ctx, n_layers), &
                cache%k_q8_sc(n_blk, n_kv_heads, n_ctx, n_layers), &
                cache%v_q8_sc(n_blk, n_kv_heads, n_ctx, n_layers), stat=astat)
    else if (ktype == FT_KV_F16) then
      call ft_f16_init_lut()
      allocate (cache%k_f16(d_h, n_kv_heads, n_ctx, n_layers), &
                cache%v_f16(d_h, n_kv_heads, n_ctx, n_layers), stat=astat)
    else
      allocate (cache%k(d_h, n_kv_heads, n_ctx, n_layers), &
                cache%v(d_h, n_kv_heads, n_ctx, n_layers), stat=astat)
    end if
    if (astat /= 0) then
      call ft_kv_cache_free(cache)
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the KV cache, try a shorter context or a smaller cache type")
      return
    end if
    call ft_kv_cache_reset(cache)

    cache%kv_type = ktype
    cache%n_layers = n_layers
    cache%n_kv_heads = n_kv_heads
    cache%d_h = d_h
    cache%n_q8_blocks = n_blk
    cache%n_ctx = n_ctx
    cache%n_used = 0
    cache%snap_pos = -1
    status = ft_status_ok()
  end subroutine ft_kv_cache_init

  subroutine ft_kv_cache_reset(cache)
    type(ft_kv_cache_t), intent(inout) :: cache

    cache%n_used = 0
    if (allocated(cache%k)) cache%k = 0.0_real32
    if (allocated(cache%v)) cache%v = 0.0_real32
    if (allocated(cache%k_f16)) cache%k_f16 = 0_int16
    if (allocated(cache%v_f16)) cache%v_f16 = 0_int16
    if (allocated(cache%k_q8)) cache%k_q8 = 0_int8
    if (allocated(cache%v_q8)) cache%v_q8 = 0_int8
    if (allocated(cache%k_q8_sc)) cache%k_q8_sc = 0_int16
    if (allocated(cache%v_q8_sc)) cache%v_q8_sc = 0_int16
    call clear_recurrent(cache)
  end subroutine ft_kv_cache_reset

  subroutine ft_kv_cache_free(cache)
    type(ft_kv_cache_t), intent(inout) :: cache

    if (allocated(cache%k)) deallocate (cache%k)
    if (allocated(cache%v)) deallocate (cache%v)
    if (allocated(cache%k_f16)) deallocate (cache%k_f16)
    if (allocated(cache%v_f16)) deallocate (cache%v_f16)
    if (allocated(cache%k_q8)) deallocate (cache%k_q8)
    if (allocated(cache%v_q8)) deallocate (cache%v_q8)
    if (allocated(cache%k_q8_sc)) deallocate (cache%k_q8_sc)
    if (allocated(cache%v_q8_sc)) deallocate (cache%v_q8_sc)
    if (allocated(cache%recurrent)) deallocate (cache%recurrent)
    if (allocated(cache%snaps)) deallocate (cache%snaps)
    cache%n_seen = 0
    cache%n_marked = -1
    cache%n_snaps = 0
    cache%snap_pos = -1
    cache%kv_type = FT_KV_F32
    cache%n_layers = 0
    cache%n_kv_heads = 0
    cache%d_h = 0
    cache%n_q8_blocks = 0
    cache%n_ctx = 0
    cache%n_used = 0
  end subroutine ft_kv_cache_free

  !> Store one token's K and V vectors (flat length d_h * n_kv_heads) at 0-based pos0.
  !> Exceeding declared context returns FT_ERR_LIMIT without silent shifting.
  subroutine ft_kv_cache_store(cache, layer, pos0, k_vec, v_vec, status)
    type(ft_kv_cache_t), intent(inout) :: cache
    integer, intent(in) :: layer, pos0
    real(real32), contiguous, intent(in) :: k_vec(:), v_vec(:)
    type(ft_status_t), intent(out) :: status
    integer :: kv_h, c, base, pos1, kv_dim, b, c0, c1, qv
    real(real32) :: amax_k, amax_v, dk, dv, idk, idv

    if (cache%kv_type == FT_KV_Q8_0) then
      if (.not. allocated(cache%k_q8) .or. .not. allocated(cache%v_q8) .or. &
          .not. allocated(cache%k_q8_sc) .or. .not. allocated(cache%v_q8_sc)) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "Q8_0 KV cache is not initialized")
        return
      end if
    else if (cache%kv_type == FT_KV_F16) then
      if (.not. allocated(cache%k_f16) .or. .not. allocated(cache%v_f16)) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "F16 KV cache is not initialized")
        return
      end if
    else
      if (.not. allocated(cache%k) .or. .not. allocated(cache%v)) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "F32 KV cache is not initialized")
        return
      end if
    end if

    if (layer < 1 .or. layer > cache%n_layers) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache layer index out of range")
      return
    end if
    if (pos0 < 0 .or. pos0 >= cache%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "KV cache position exceeds declared context length")
      return
    end if

    kv_dim = cache%d_h * cache%n_kv_heads
    if (size(k_vec) < kv_dim .or. size(v_vec) < kv_dim) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV vector shorter than d_h * n_kv_heads")
      return
    end if

    pos1 = pos0 + 1
    if (cache%kv_type == FT_KV_Q8_0) then
      do kv_h = 1, cache%n_kv_heads
        base = (kv_h - 1) * cache%d_h
        do b = 1, cache%n_q8_blocks
          c0 = (b - 1) * FT_KV_Q8_BLK + 1
          c1 = min(cache%d_h, b * FT_KV_Q8_BLK)
          amax_k = 0.0_real32
          amax_v = 0.0_real32
          do c = c0, c1
            if (ieee_is_finite(k_vec(base + c))) then
              if (abs(k_vec(base + c)) > amax_k) amax_k = abs(k_vec(base + c))
            end if
            if (ieee_is_finite(v_vec(base + c))) then
              if (abs(v_vec(base + c)) > amax_v) amax_v = abs(v_vec(base + c))
            end if
          end do
          dk = amax_k / 127.0_real32
          dv = amax_v / 127.0_real32
          if (dk > tiny(1.0_real32) .and. ieee_is_finite(dk)) then
            cache%k_q8_sc(b, kv_h, pos1, layer) = u16_to_i16(ft_f32_to_f16_bits(dk))
            idk = 1.0_real32 / dk
            do c = c0, c1
              if (ieee_is_finite(k_vec(base + c))) then
                qv = max(-127, min(127, nint(k_vec(base + c) * idk)))
              else
                qv = 0
              end if
              cache%k_q8(c, kv_h, pos1, layer) = int(qv, int8)
            end do
          else
            cache%k_q8_sc(b, kv_h, pos1, layer) = 0_int16
            cache%k_q8(c0:c1, kv_h, pos1, layer) = 0_int8
          end if
          if (dv > tiny(1.0_real32) .and. ieee_is_finite(dv)) then
            cache%v_q8_sc(b, kv_h, pos1, layer) = u16_to_i16(ft_f32_to_f16_bits(dv))
            idv = 1.0_real32 / dv
            do c = c0, c1
              if (ieee_is_finite(v_vec(base + c))) then
                qv = max(-127, min(127, nint(v_vec(base + c) * idv)))
              else
                qv = 0
              end if
              cache%v_q8(c, kv_h, pos1, layer) = int(qv, int8)
            end do
          else
            cache%v_q8_sc(b, kv_h, pos1, layer) = 0_int16
            cache%v_q8(c0:c1, kv_h, pos1, layer) = 0_int8
          end if
        end do
      end do
    else if (cache%kv_type == FT_KV_F16) then
      do kv_h = 1, cache%n_kv_heads
        base = (kv_h - 1) * cache%d_h
        do c = 1, cache%d_h
          cache%k_f16(c, kv_h, pos1, layer) = u16_to_i16(ft_f32_to_f16_bits(k_vec(base + c)))
          cache%v_f16(c, kv_h, pos1, layer) = u16_to_i16(ft_f32_to_f16_bits(v_vec(base + c)))
        end do
      end do
    else
      do kv_h = 1, cache%n_kv_heads
        base = (kv_h - 1) * cache%d_h
        do c = 1, cache%d_h
          cache%k(c, kv_h, pos1, layer) = k_vec(base + c)
          cache%v(c, kv_h, pos1, layer) = v_vec(base + c)
        end do
      end do
    end if

    if (pos1 > cache%n_used) cache%n_used = pos1
    status = ft_status_ok()
  end subroutine ft_kv_cache_store

  !> Save the used portion of a KV cache and its cached prompt prefix to a
  !> compact pure-Fortran stream file ("FTKV0001") verified by model SHA-256.
  !> A cache with recurrent state adds that state and its mark ("FTKV0002").
  !> It can be saved only at the present position or at the mark.
  subroutine ft_kv_cache_save(path, cache, model_sha256, prompt_ids, status, n_used_override, replace)
    character(len=*), intent(in) :: path
    type(ft_kv_cache_t), intent(in) :: cache
    character(len=64), intent(in) :: model_sha256
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: n_used_override
    logical, intent(in), optional :: replace !! overwrite an existing file
    logical :: over
    integer :: u, ios, n_save, close_ios, s_save, s_mark
    integer(int32) :: endian_tag, n_prompt, n_used32, n_lay32, n_kvh32, d_h32, mark32
    character(len=8) :: magic
    logical :: from_mark

    if (cache%n_layers <= 0 .or. cache%n_used < 0 .or. cache%n_used > cache%n_ctx) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache is not initialized for save")
      return
    end if
    over = .false.
    if (present(replace)) over = replace
    n_save = cache%n_used
    if (present(n_used_override)) then
      if (n_used_override < 0 .or. n_used_override > cache%n_used) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "KV save n_used_override out of range")
        return
      end if
      n_save = n_used_override
    end if
    magic = "FTKV0001"
    from_mark = .false.
    s_save = 0
    if (allocated(cache%recurrent)) then
      if (resumable(cache, n_save) /= n_save) then
        status = ft_status_err(FT_ERR_INVALID_ARG, "the recurrent state was not kept for this position")
        return
      end if
      magic = "FTKV0002"
      from_mark = cache%n_seen /= n_save
      if (from_mark) then
        s_save = find_exact_snap(cache, n_save)
        if (s_save == 0) then
          status = ft_status_err(FT_ERR_INVALID_ARG, "the recurrent state was not kept for this position")
          return
        end if
      end if
    end if
    if (size(prompt_ids,kind=int64)>cache%n_ctx) then
      status = ft_status_err(FT_ERR_LIMIT, "KV snapshot prompt exceeds active context length")
      return
    end if
    n_prompt = size(prompt_ids, kind=int32)
    endian_tag = 1_int32
    n_used32 = int(n_save, int32)
    n_lay32  = int(cache%n_layers, int32)
    n_kvh32  = int(cache%n_kv_heads, int32)
    d_h32    = int(cache%d_h, int32)

    open (newunit=u, file=path, access="stream", form="unformatted", &
          status=trim(merge("replace", "new    ", over)), action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot create a new file (does its directory exist?): " // trim(path))
      return
    end if

    write (u, iostat=ios) magic, endian_tag, cache%kv_type, n_lay32, n_kvh32, &
                          d_h32, n_used32, model_sha256, n_prompt
    if (ios == 0 .and. n_prompt > 0_int32) write (u, iostat=ios) prompt_ids(1:n_prompt)
    if (ios == 0 .and. n_save > 0) then
      if (cache%kv_type == FT_KV_Q8_0) then
        write (u, iostat=ios) cache%k_q8(:, :, 1:n_save, :)
        if (ios == 0) write (u, iostat=ios) cache%v_q8(:, :, 1:n_save, :)
        if (ios == 0) write (u, iostat=ios) cache%k_q8_sc(:, :, 1:n_save, :)
        if (ios == 0) write (u, iostat=ios) cache%v_q8_sc(:, :, 1:n_save, :)
      else if (cache%kv_type == FT_KV_F16) then
        write (u, iostat=ios) cache%k_f16(:, :, 1:n_save, :)
        if (ios == 0) write (u, iostat=ios) cache%v_f16(:, :, 1:n_save, :)
      else
        write (u, iostat=ios) cache%k(:, :, 1:n_save, :)
        if (ios == 0) write (u, iostat=ios) cache%v(:, :, 1:n_save, :)
      end if
    end if
    if (ios == 0 .and. allocated(cache%recurrent)) then
      mark32 = -1_int32
      s_mark = 0
      if (n_save > 1) s_mark = find_latest_snap(cache, n_save - 1)
      if (s_mark > 0) then
        if (cache%snap_pos(s_mark) > 0) mark32 = int(cache%snap_pos(s_mark), int32)
      end if
      write (u, iostat=ios) state_shape(cache%recurrent), mark32
      if (from_mark) then
        if (ios == 0) call write_state(u, cache%snaps(:, s_save), ios)
      else
        if (ios == 0) call write_state(u, cache%recurrent, ios)
      end if
      if (ios == 0 .and. mark32 > 0_int32) call write_state(u, cache%snaps(:, s_mark), ios)
    end if
    ! Leave no half-written snapshot behind.
    if (ios /= 0) then
      close (u, status="delete", iostat=close_ios)
    else
      close (u, iostat=close_ios)
    end if
    if (ios /= 0 .or. close_ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "write error saving KV snapshot: " // trim(path))
      return
    end if
    status = ft_status_ok()
  end subroutine ft_kv_cache_save

  !> Layers, width, heads, channels and history length, as in the file.
  pure function state_shape(state) result(shape5)
    type(ft_recurrent_t), intent(in) :: state(:)
    integer(int32) :: shape5(5)

    shape5(1) = size(state, kind=int32)
    shape5(2) = size(state(1)%s, 1, kind=int32)
    shape5(3) = size(state(1)%s, 3, kind=int32)
    shape5(4) = size(state(1)%hist, 1, kind=int32)
    shape5(5) = size(state(1)%hist, 2, kind=int32)
  end function state_shape

  subroutine write_state(u, state, ios)
    integer, intent(in) :: u
    type(ft_recurrent_t), intent(in) :: state(:)
    integer, intent(out) :: ios
    integer :: l

    ios = 0
    do l = 1, size(state)
      if (ios == 0) write (u, iostat=ios) state(l)%s
      if (ios == 0) write (u, iostat=ios) state(l)%hist
    end do
  end subroutine write_state

  subroutine read_state(u, state, ios, finite)
    integer, intent(in) :: u
    type(ft_recurrent_t), intent(inout) :: state(:)
    integer, intent(out) :: ios
    logical, intent(inout) :: finite
    integer :: l

    ios = 0
    do l = 1, size(state)
      read (u, iostat=ios) state(l)%s
      if (ios == 0) read (u, iostat=ios) state(l)%hist
      if (ios /= 0) return
      finite = finite .and. all(ieee_is_finite(state(l)%s)) .and. all(ieee_is_finite(state(l)%hist))
    end do
  end subroutine read_state

  !> Load a pure-Fortran KV snapshot ("FTKV0001", or "FTKV0002" for a cache with
  !> recurrent state) into an initialized KV cache, validating endianness, shape, KV type, and model SHA-256 digest.
  subroutine ft_kv_cache_load(path, cache, expected_sha256, prompt_ids, status)
    character(len=*), intent(in) :: path
    type(ft_kv_cache_t), intent(inout) :: cache
    character(len=64), intent(in) :: expected_sha256
    integer(int32), allocatable, intent(out) :: prompt_ids(:)
    type(ft_status_t), intent(out) :: status
    character(len=8) :: magic
    character(len=64) :: file_sha
    integer(int32) :: endian_tag, kv_t, n_lay32, n_kvh32, d_h32, n_used32, n_prompt
    integer(int64) :: fsize, expected_bytes, kv_elem_bytes, head_tok_bytes, state_bytes
    integer(int32) :: file_shape(5), mark32
    logical :: finite_payload
    integer :: u, ios, astat, l

    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open KV snapshot for read: " // trim(path))
      return
    end if

    fsize = -1_int64
    inquire (unit=u, size=fsize, iostat=ios)
    if (ios /= 0) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "cannot stat KV snapshot: " // trim(path))
      return
    end if
    if (fsize < FT_KV_HEADER_BYTES) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "KV snapshot file missing or truncated: " // trim(path))
      return
    end if

    magic = ""
    read (u, iostat=ios) magic, endian_tag, kv_t, n_lay32, n_kvh32, d_h32, &
                         n_used32, file_sha, n_prompt
    if (ios /= 0) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "invalid KV snapshot header: " // trim(path))
      return
    end if
    if ((magic == "FTKV0001" .and. allocated(cache%recurrent)) .or. &
        (magic == "FTKV0002" .and. .not. allocated(cache%recurrent))) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "KV snapshot is from another kind of model")
      return
    end if
    if (magic /= "FTKV0001" .and. magic /= "FTKV0002") then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "invalid KV snapshot header: " // trim(path))
      return
    end if
    if (endian_tag /= 1_int32) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "KV snapshot endianness mismatch")
      return
    end if
    if (len_trim(expected_sha256) > 0 .and. expected_sha256 /= repeat("0", 64) .and. &
        file_sha /= expected_sha256) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "KV snapshot is from another model, adapter or rope setting")
      return
    end if
    if (kv_t /= cache%kv_type .or. int(n_lay32) /= cache%n_layers .or. &
        int(n_kvh32) /= cache%n_kv_heads .or. int(d_h32) /= cache%d_h) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "KV snapshot geometry or KV type mismatch")
      return
    end if
    if (n_used32 < 0_int32 .or. int(n_used32) > cache%n_ctx .or. &
        n_prompt < 0_int32 .or. int(n_prompt) > cache%n_ctx) then
      close (u)
      status = ft_status_err(FT_ERR_LIMIT, "KV snapshot exceeds active context length")
      return
    end if
    if (cache%kv_type == FT_KV_Q8_0) then
      head_tok_bytes = 2_int64 * (int(cache%d_h, int64) + 2_int64 * int(cache%n_q8_blocks, int64))
      expected_bytes = FT_KV_HEADER_BYTES + 4_int64 * int(n_prompt, int64) + &
                  head_tok_bytes * int(cache%n_kv_heads, int64) * &
                  int(n_used32, int64) * int(cache%n_layers, int64)
    else
      if (cache%kv_type == FT_KV_F16) then
        kv_elem_bytes = 4_int64 ! 2B K + 2B V
      else
        kv_elem_bytes = 8_int64 ! 4B K + 4B V
      end if
      expected_bytes = FT_KV_HEADER_BYTES + 4_int64 * int(n_prompt, int64) + &
                  kv_elem_bytes * int(cache%d_h, int64) * int(cache%n_kv_heads, int64) * &
                  int(n_used32, int64) * int(cache%n_layers, int64)
    end if
    mark32 = -1_int32
    state_bytes = 0_int64
    if (allocated(cache%recurrent) .and. fsize >= expected_bytes + FT_KV_STATE_HEADER_BYTES) then
      read (u, pos=expected_bytes + 1_int64, iostat=ios) file_shape, mark32
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "cannot read the recurrent state header in KV snapshot")
        return
      end if
      if (any(file_shape /= state_shape(cache%recurrent)) .or. mark32 < -1_int32 .or. mark32 == 0_int32 .or. &
          mark32 >= max(n_used32, 1_int32)) then
        close (u)
        status = ft_status_err(FT_ERR_FORMAT, "KV snapshot has another recurrent state layout")
        return
      end if
      do l = 1, size(cache%recurrent)
        state_bytes = state_bytes + 4_int64 * (size(cache%recurrent(l)%s, kind=int64) + &
                                               size(cache%recurrent(l)%hist, kind=int64))
      end do
      expected_bytes = expected_bytes + FT_KV_STATE_HEADER_BYTES + merge(2_int64, 1_int64, mark32 > 0_int32) * state_bytes
    else if (allocated(cache%recurrent)) then
      expected_bytes = expected_bytes + FT_KV_STATE_HEADER_BYTES
    end if
    if (fsize < expected_bytes) then
      close (u)
      status = ft_status_err(FT_ERR_IO, "KV snapshot truncated relative to header counts")
      return
    else if (fsize > expected_bytes) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "unexpected trailing bytes in KV snapshot")
      return
    end if

    allocate (prompt_ids(n_prompt), stat=astat)
    if (astat /= 0) then
      close (u)
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating KV snapshot prompt IDs")
      return
    end if
    if (n_prompt > 0_int32) then
      read (u, pos=FT_KV_HEADER_BYTES + 1_int64, iostat=ios) prompt_ids(1:n_prompt)
      if (ios /= 0) then
        close (u)
        status = ft_status_err(FT_ERR_IO, "truncated prompt IDs in KV snapshot")
        return
      end if
    end if

    call ft_kv_cache_reset(cache)
    finite_payload = .false.
    if (n_used32 > 0_int32) then
      if (cache%kv_type == FT_KV_Q8_0) then
        if (.not. allocated(cache%k_q8) .or. .not. allocated(cache%v_q8) .or. &
            .not. allocated(cache%k_q8_sc) .or. .not. allocated(cache%v_q8_sc)) then
          close (u)
          status = ft_status_err(FT_ERR_INVALID_ARG, "Q8_0 KV cache buffers not allocated")
          return
        end if
        read (u, iostat=ios) cache%k_q8(:, :, 1:n_used32, :)
        if (ios == 0) read (u, iostat=ios) cache%v_q8(:, :, 1:n_used32, :)
        if (ios == 0) read (u, iostat=ios) cache%k_q8_sc(:, :, 1:n_used32, :)
        if (ios == 0) read (u, iostat=ios) cache%v_q8_sc(:, :, 1:n_used32, :)
        if (ios == 0) then
          finite_payload = all(ibits(cache%k_q8_sc(:,:,1:n_used32,:),10,5) /= 31) .and. &
                           all(ibits(cache%v_q8_sc(:,:,1:n_used32,:),10,5) /= 31)
        end if
      else if (cache%kv_type == FT_KV_F16) then
        if (.not. allocated(cache%k_f16) .or. .not. allocated(cache%v_f16)) then
          close (u)
          status = ft_status_err(FT_ERR_INVALID_ARG, "F16 KV cache buffers not allocated")
          return
        end if
        read (u, iostat=ios) cache%k_f16(:, :, 1:n_used32, :)
        if (ios == 0) read (u, iostat=ios) cache%v_f16(:, :, 1:n_used32, :)
        if (ios == 0) then
          finite_payload = all(ibits(cache%k_f16(:,:,1:n_used32,:),10,5) /= 31) .and. &
                           all(ibits(cache%v_f16(:,:,1:n_used32,:),10,5) /= 31)
        end if
      else
        if (.not. allocated(cache%k) .or. .not. allocated(cache%v)) then
          close (u)
          status = ft_status_err(FT_ERR_INVALID_ARG, "F32 KV cache buffers not allocated")
          return
        end if
        read (u, iostat=ios) cache%k(:, :, 1:n_used32, :)
        if (ios == 0) read (u, iostat=ios) cache%v(:, :, 1:n_used32, :)
        if (ios == 0) then
          finite_payload = all(ieee_is_finite(cache%k(:,:,1:n_used32,:))) .and. &
                           all(ieee_is_finite(cache%v(:,:,1:n_used32,:)))
        end if
      end if
      if (ios /= 0) then
        close (u)
        call ft_kv_cache_reset(cache)
        deallocate(prompt_ids)
        status = ft_status_err(FT_ERR_IO, "truncated KV payload in snapshot")
        return
      else if (.not.finite_payload) then
        close (u)
        call ft_kv_cache_reset(cache)
        deallocate(prompt_ids)
        status = ft_status_err(FT_ERR_FORMAT, "non-finite value or scale in KV snapshot payload")
        return
      end if
    end if
    if (allocated(cache%recurrent)) then
      finite_payload = .true.
      read (u, pos=fsize - merge(2_int64, 1_int64, mark32 > 0_int32) * state_bytes + 1_int64, iostat=ios)
      if (ios == 0) call read_state(u, cache%recurrent, ios, finite_payload)
      if (ios == 0 .and. mark32 > 0_int32) call read_state(u, cache%snaps(:, 1), ios, finite_payload)
      if (ios /= 0 .or. .not. finite_payload) then
        close (u)
        call ft_kv_cache_reset(cache)
        deallocate (prompt_ids)
        if (ios /= 0) then
          status = ft_status_err(FT_ERR_IO, "truncated recurrent state in KV snapshot")
        else
          status = ft_status_err(FT_ERR_FORMAT, "non-finite recurrent state in KV snapshot")
        end if
        return
      end if
      cache%n_seen = int(n_used32)
      cache%snap_pos = -1
      if (mark32 > 0_int32) cache%snap_pos(1) = int(mark32)
      call sync_snap_summary(cache)
    end if
    close (u)
    cache%n_used = int(n_used32)
    status = ft_status_ok()
  end subroutine ft_kv_cache_load

  !> Wave 16: Compute a content-addressed FIPS 202 SHA3-256 radix prefix key
  !> binding (model_sha256, kv_type, prompt_ids(1:n_prefix)).
  subroutine ft_kv_radix_key(model_sha256, kv_type, prompt_ids, n_prefix, key_hex)
    character(len=64), intent(in) :: model_sha256
    integer(int32), intent(in) :: kv_type
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: n_prefix
    character(len=64), intent(out) :: key_hex
    type(ft_keccak_ctx_t) :: ctx
    integer(int8) :: raw(32), word4(4)
    character(len=16), parameter :: HEX = "0123456789abcdef"
    integer :: i, b, hi, lo
    integer(int32) :: v

    call ft_keccak_init(ctx, 136, 6)
    call ft_keccak_absorb_str(ctx, "FTKV-RADIX-V1:" // model_sha256)
    call pack_i32_le(kv_type, word4)
    call ft_keccak_absorb(ctx, word4, 4_int64)
    do i = 1, min(n_prefix, size(prompt_ids))
      v = prompt_ids(i)
      call pack_i32_le(v, word4)
      call ft_keccak_absorb(ctx, word4, 4_int64)
    end do
    call ft_keccak_squeeze(ctx, raw, 32)
    do i = 1, 32
      b = int(iand(int(raw(i), int32), 255_int32))
      hi = b / 16 + 1
      lo = mod(b, 16) + 1
      key_hex(2 * i - 1:2 * i - 1) = HEX(hi:hi)
      key_hex(2 * i:2 * i)         = HEX(lo:lo)
    end do
  end subroutine ft_kv_radix_key

  pure subroutine pack_i32_le(v, out4)
    integer(int32), intent(in) :: v
    integer(int8), intent(out) :: out4(4)
    integer :: k
    integer(int32) :: m
    do k = 0, 3
      m = iand(ishft(v, -8 * k), 255_int32)
      if (m >= 128_int32) then
        out4(k + 1) = int(m - 256_int32, int8)
      else
        out4(k + 1) = int(m, int8)
      end if
    end do
  end subroutine pack_i32_le

  !> Save the prefix KV state into a content-addressed SHA3-256 radix file
  !> inside cache_dir (<dir>/<sha3_256(1:32)>.ftkv). With recurrent state the
  !> entry ends at the latest position that can be continued, which may be
  !> shorter than n_prefix. A short prompt can leave nothing to save.
  subroutine ft_kv_radix_save(cache_dir, cache, model_sha256, prompt_ids, n_prefix, status)
    character(len=*), intent(in) :: cache_dir
    type(ft_kv_cache_t), intent(in) :: cache
    character(len=64), intent(in) :: model_sha256
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: n_prefix
    type(ft_status_t), intent(out) :: status
    character(len=64) :: key_hex
    character(len=:), allocatable :: fpath
    type(ft_kv_cache_t) :: held
    type(ft_delta_shape_t) :: dshape
    integer(int32), allocatable :: held_ids(:)
    integer :: n_p, u, ios, sh(5)
    logical :: exists

    n_p = min(n_prefix, min(size(prompt_ids), cache%n_used))
    if (n_p <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "radix KV save requires positive prefix length")
      return
    end if
    n_p = resumable(cache, n_p)
    if (n_p == 0) then
      status = ft_status_ok()
      return
    end if
    call ft_kv_radix_key(model_sha256, cache%kv_type, prompt_ids, n_p, key_hex)
    fpath = trim(cache_dir) // "/" // key_hex(1:32) // ".ftkv"

    ! Keep a sound entry. Replace one that a full disk or a stopped run cut short.
    inquire (file=fpath, exist=exists)
    if (exists) then
      call ft_kv_cache_init(held, cache%n_layers, cache%n_kv_heads, cache%d_h, n_p, status, cache%kv_type)
      if (.not. ft_is_ok(status)) return
      if (allocated(cache%recurrent)) then
        sh = int(state_shape(cache%recurrent))
        dshape%d = sh(2)
        dshape%heads = sh(3)
        dshape%key_heads = max(1, (sh(4) - sh(2) * sh(3)) / (2 * sh(2)))
        dshape%kernel = sh(5) + 1
        call ft_kv_cache_add_recurrent(held, sh(1), dshape, status)
        if (.not. ft_is_ok(status)) then
          call ft_kv_cache_free(held)
          return
        end if
      end if
      call ft_kv_cache_load(fpath, held, model_sha256, held_ids, status)
      call ft_kv_cache_free(held)
      if (ft_is_ok(status)) return
      ! Delete first, so a link to another file is removed and not written through.
      ! Flang on Windows cannot delete, and there the file is replaced in place.
      open (newunit=u, file=fpath, status="old", action="readwrite", iostat=ios)
      if (ios == 0) close (u, status="delete", iostat=ios)
      inquire (file=fpath, exist=exists)
    end if
    ! Zero-copy prefix save via n_used_override
    call ft_kv_cache_save(fpath, cache, model_sha256, prompt_ids(1:n_p), status, &
                          n_used_override=n_p, replace=exists)
  end subroutine ft_kv_radix_save

  !> Probe cache_dir for the longest content-addressed SHA3-256 prefix matching
  !> prompt_ids(1:k), load it into cache, and return matched_len (0 on miss).
  !> Uses a single incremental Keccak context for O(N) prefix hashing.
  subroutine ft_kv_radix_load_longest(cache_dir, cache, model_sha256, prompt_ids, matched_len, status)
    character(len=*), intent(in) :: cache_dir
    type(ft_kv_cache_t), intent(inout) :: cache
    character(len=64), intent(in) :: model_sha256
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(out) :: matched_len
    type(ft_status_t), intent(out) :: status
    type(ft_keccak_ctx_t) :: ctx, ctx_snap
    integer(int8) :: raw(32), word4(4)
    character(len=16), parameter :: HEX = "0123456789abcdef"
    character(len=32), allocatable :: keys(:)
    character(len=:), allocatable :: fpath
    integer(int32), allocatable :: loaded_ids(:)
    type(ft_status_t) :: lst
    integer :: k, max_k, i, b, hi, lo, astat
    logical :: ex

    matched_len = 0
    max_k = min(size(prompt_ids), cache%n_ctx)
    if (max_k <= 0 .or. len_trim(cache_dir) == 0) then
      status = ft_status_ok()
      return
    end if

    allocate (keys(max_k), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "out of memory allocating radix key buffer")
      return
    end if

    call ft_keccak_init(ctx, 136, 6)
    call ft_keccak_absorb_str(ctx, "FTKV-RADIX-V1:" // model_sha256)
    call pack_i32_le(cache%kv_type, word4)
    call ft_keccak_absorb(ctx, word4, 4_int64)
    do k = 1, max_k
      call pack_i32_le(prompt_ids(k), word4)
      call ft_keccak_absorb(ctx, word4, 4_int64)
      ctx_snap = ctx
      call ft_keccak_squeeze(ctx_snap, raw, 32)
      do i = 1, 16
        b = int(iand(int(raw(i), int32), 255_int32))
        hi = b / 16 + 1
        lo = mod(b, 16) + 1
        keys(k)(2 * i - 1:2 * i - 1) = HEX(hi:hi)
        keys(k)(2 * i:2 * i)         = HEX(lo:lo)
      end do
    end do

    do k = max_k, 1, -1
      fpath = trim(cache_dir) // "/" // keys(k) // ".ftkv"
      inquire (file=fpath, exist=ex)
      if (.not. ex) cycle

      call ft_kv_cache_load(fpath, cache, model_sha256, loaded_ids, lst)
      if (ft_is_ok(lst) .and. allocated(loaded_ids)) then
        if (size(loaded_ids) == k .and. cache%n_used == k) then
          if (all(loaded_ids(1:k) == prompt_ids(1:k))) then
            matched_len = k
            deallocate (loaded_ids, keys)
            status = ft_status_ok()
            return
          end if
        end if
      end if
      if (allocated(loaded_ids)) deallocate (loaded_ids)
      call ft_kv_cache_reset(cache)
    end do
    deallocate (keys)
    status = ft_status_ok()
  end subroutine ft_kv_radix_load_longest

end module ft_kv_cache
