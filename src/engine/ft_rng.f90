!> Wave 11 K15 random number generator: xoshiro128** (Blackman & Vigna v1.1)
!> in 100% standard Fortran 2018 with 32-bit unsigned words held in masked int64.
!>
!> Guarantees (docs/math/04-decoding.md & Issue #19):
!>   - Zero unsigned extensions, zero signed overflow (products stay below 2**36).
!>   - Reproduces authors' C reference checksums on state (1,2,3,4):
!>       XOR = 6769285, SUM = 2148380728420541 over the first 10**6 outputs.
!>   - Standard 24-bit uniform [0, 1) via scale(real(ishft(w, -8), real32), -24)
!>     for inverse-CDF sampling.
!>   - Exact 23-bit midpoint uniform U = scale(real(2*k + 1, real32), -24)
!>     (k = ishft(w, -9) in 0..2**23-1) for Gumbel-max sampling so U is strictly
!>     in [2**-24, 1 - 2**-24] and -log(-log(U)) is always finite (Issue #19).
module ft_rng
  use ft_kinds, only: int64, real32
  implicit none
  private

  public :: FT_RNG_MASK32, ft_rng_t
  public :: ft_rng_seed, ft_rng_set_state, ft_rng_next_u32
  public :: ft_rng_uniform_from_u32, ft_rng_uniform_f32
  public :: ft_rng_gumbel_u_from_u32, ft_rng_gumbel_u_f32, ft_rng_gumbel_f32

  integer(int64), parameter :: FT_RNG_MASK32 = 4294967295_int64

  type :: ft_rng_t
    integer(int64) :: s(4) = [1_int64, 2_int64, 3_int64, 4_int64]
  end type ft_rng_t

contains

  pure integer(int64) function rotl32(x, k) result(y)
    integer(int64), intent(in) :: x
    integer, intent(in) :: k
    y = iand(ior(ishft(x, k), ishft(x, k - 32)), FT_RNG_MASK32)
  end function rotl32

  pure integer(int64) function xorshift32_step(st) result(nxt)
    integer(int64), intent(in) :: st
    integer(int64) :: x

    x = iand(st, FT_RNG_MASK32)
    if (x == 0_int64) x = 2463534242_int64
    x = iand(ieor(x, ishft(x, 13)), FT_RNG_MASK32)
    x = iand(ieor(x, ishft(x, -17)), FT_RNG_MASK32)
    x = iand(ieor(x, ishft(x, 5)), FT_RNG_MASK32)
    nxt = x
  end function xorshift32_step

  !> Seed xoshiro128** from a 64-bit seed via splitmix/xorshift32 mixing.
  !> Guarantees a non-zero 128-bit state for every input seed including 0.
  pure subroutine ft_rng_seed(rng, seed)
    type(ft_rng_t), intent(out) :: rng
    integer(int64), intent(in) :: seed
    integer(int64) :: st
    integer :: i

    st = iand(ieor(iand(seed, FT_RNG_MASK32), ishft(seed, -32)), FT_RNG_MASK32)
    if (st == 0_int64) st = 19571957_int64
    do i = 1, 4
      st = xorshift32_step(st)
      rng%s(i) = st
    end do
    if (rng%s(1) == 0_int64 .and. rng%s(2) == 0_int64 .and. &
        rng%s(3) == 0_int64 .and. rng%s(4) == 0_int64) then
      rng%s(1) = 1_int64
    end if
  end subroutine ft_rng_seed

  !> Set raw 4 x 32-bit state explicitly (masks to 32 bits; enforces non-zero).
  pure subroutine ft_rng_set_state(rng, s0, s1, s2, s3)
    type(ft_rng_t), intent(out) :: rng
    integer(int64), intent(in) :: s0, s1, s2, s3

    rng%s(1) = iand(s0, FT_RNG_MASK32)
    rng%s(2) = iand(s1, FT_RNG_MASK32)
    rng%s(3) = iand(s2, FT_RNG_MASK32)
    rng%s(4) = iand(s3, FT_RNG_MASK32)
    if (rng%s(1) == 0_int64 .and. rng%s(2) == 0_int64 .and. &
        rng%s(3) == 0_int64 .and. rng%s(4) == 0_int64) then
      rng%s(1) = 1_int64
    end if
  end subroutine ft_rng_set_state

  !> Advance xoshiro128** by one step and return unsigned 32-bit output in int64.
  pure subroutine ft_rng_next_u32(rng, res)
    type(ft_rng_t), intent(inout) :: rng
    integer(int64), intent(out) :: res
    integer(int64) :: t

    res = iand(rotl32(iand(rng%s(2) * 5_int64, FT_RNG_MASK32), 7) * 9_int64, FT_RNG_MASK32)
    t = iand(ishft(rng%s(2), 9), FT_RNG_MASK32)
    rng%s(3) = ieor(rng%s(3), rng%s(1))
    rng%s(4) = ieor(rng%s(4), rng%s(2))
    rng%s(2) = ieor(rng%s(2), rng%s(3))
    rng%s(1) = ieor(rng%s(1), rng%s(4))
    rng%s(3) = ieor(rng%s(3), t)
    rng%s(4) = rotl32(rng%s(4), 11)
  end subroutine ft_rng_next_u32

  !> Standard 24-bit uniform float in [0, 1) from a 32-bit word (inverse-CDF draws).
  pure real(real32) function ft_rng_uniform_from_u32(w) result(u)
    integer(int64), intent(in) :: w
    integer(int64) :: top24

    top24 = ishft(iand(w, FT_RNG_MASK32), -8)
    u = scale(real(top24, real32), -24)
  end function ft_rng_uniform_from_u32

  pure subroutine ft_rng_uniform_f32(rng, u)
    type(ft_rng_t), intent(inout) :: rng
    real(real32), intent(out) :: u
    integer(int64) :: w

    call ft_rng_next_u32(rng, w)
    u = ft_rng_uniform_from_u32(w)
  end subroutine ft_rng_uniform_f32

  !> Issue #19 23-bit midpoint uniform in [2**-24, 1 - 2**-24] for Gumbel-max:
  !>   k = top 23 bits in 0..2**23 - 1
  !>   U = (2*k + 1) * 2**-24  (exact in binary32 for every k, strictly in (0, 1)).
  pure real(real32) function ft_rng_gumbel_u_from_u32(w) result(u)
    integer(int64), intent(in) :: w
    integer(int64) :: k23

    k23 = ishft(iand(w, FT_RNG_MASK32), -9)
    u = scale(real(2_int64 * k23 + 1_int64, real32), -24)
  end function ft_rng_gumbel_u_from_u32

  pure subroutine ft_rng_gumbel_u_f32(rng, u)
    type(ft_rng_t), intent(inout) :: rng
    real(real32), intent(out) :: u
    integer(int64) :: w

    call ft_rng_next_u32(rng, w)
    u = ft_rng_gumbel_u_from_u32(w)
  end subroutine ft_rng_gumbel_u_f32

  !> Draw a guaranteed-finite standard Gumbel(0, 1) variate: -log(-log(U)).
  pure subroutine ft_rng_gumbel_f32(rng, g)
    type(ft_rng_t), intent(inout) :: rng
    real(real32), intent(out) :: g
    real(real32) :: u

    call ft_rng_gumbel_u_f32(rng, u)
    g = -log(-log(u))
  end subroutine ft_rng_gumbel_f32

end module ft_rng
