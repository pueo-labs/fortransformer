!> Wave 3 F32 KV cache (Kernel K10).
!> Layout: K(d_h, n_kv_heads, n_ctx, n_layers) and V(d_h, n_kv_heads, n_ctx, n_layers).
!> Position is the slowest index inside each layer so appending a token writes
!> contiguous head slabs and attention reads K(:, kv_h, t, layer) contiguously.
!> Allocated once at init; context overflow returns FT_ERR_LIMIT (never shifts).
module ft_kv_cache
  use ft_kinds, only: int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use ft_bytes, only: ft_safe_mul_i64
  implicit none
  private

  public :: ft_kv_cache_t
  public :: ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, ft_kv_cache_store

  ! Safety cap: 8 GiB for a single F32 KV cache allocation
  integer(int64), parameter :: FT_KV_MAX_BYTES = 8589934592_int64

  type :: ft_kv_cache_t
    integer :: n_layers = 0
    integer :: n_kv_heads = 0
    integer :: d_h = 0
    integer :: n_ctx = 0
    integer :: n_used = 0
    real(real32), allocatable :: k(:, :, :, :)
    real(real32), allocatable :: v(:, :, :, :)
  end type ft_kv_cache_t

contains

  subroutine ft_kv_cache_init(cache, n_layers, n_kv_heads, d_h, n_ctx, status)
    type(ft_kv_cache_t), intent(out) :: cache
    integer, intent(in) :: n_layers, n_kv_heads, d_h, n_ctx
    type(ft_status_t), intent(out) :: status
    integer(int64) :: elems, next_elems, total_bytes
    logical :: ok

    if (n_layers <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0 .or. n_ctx <= 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache dimensions must be positive")
      return
    end if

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
    call ft_safe_mul_i64(next_elems, 8_int64, total_bytes, ok)
    if (.not. ok .or. total_bytes > FT_KV_MAX_BYTES) then
      status = ft_status_err(FT_ERR_LIMIT, "KV cache exceeds safety byte limit")
      return
    end if

    allocate (cache%k(d_h, n_kv_heads, n_ctx, n_layers))
    allocate (cache%v(d_h, n_kv_heads, n_ctx, n_layers))
    cache%k = 0.0_real32
    cache%v = 0.0_real32
    cache%n_layers = n_layers
    cache%n_kv_heads = n_kv_heads
    cache%d_h = d_h
    cache%n_ctx = n_ctx
    cache%n_used = 0
    status = ft_status_ok()
  end subroutine ft_kv_cache_init

  subroutine ft_kv_cache_reset(cache)
    type(ft_kv_cache_t), intent(inout) :: cache

    cache%n_used = 0
    if (allocated(cache%k)) cache%k = 0.0_real32
    if (allocated(cache%v)) cache%v = 0.0_real32
  end subroutine ft_kv_cache_reset

  subroutine ft_kv_cache_free(cache)
    type(ft_kv_cache_t), intent(inout) :: cache

    if (allocated(cache%k)) deallocate (cache%k)
    if (allocated(cache%v)) deallocate (cache%v)
    cache%n_layers = 0
    cache%n_kv_heads = 0
    cache%d_h = 0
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
    integer :: kv_h, c, base, pos1, kv_dim

    if (.not. allocated(cache%k) .or. .not. allocated(cache%v)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "KV cache is not initialized")
      return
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
    do kv_h = 1, cache%n_kv_heads
      base = (kv_h - 1) * cache%d_h
      do c = 1, cache%d_h
        cache%k(c, kv_h, pos1, layer) = k_vec(base + c)
        cache%v(c, kv_h, pos1, layer) = v_vec(base + c)
      end do
    end do

    if (pos1 > cache%n_used) cache%n_used = pos1
    status = ft_status_ok()
  end subroutine ft_kv_cache_store

end module ft_kv_cache
