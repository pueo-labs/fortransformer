!> Wave 11 K14 token sampling: temperature, repetition penalty, top-k, min-p,
!> top-p (nucleus), deterministic O(V log V) stable bottom-up merge sort with
!> lowest-ID tie-breaking, and inverse-CDF or Gumbel-max draws (docs/math/04-decoding.md).
module ft_sampler
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, &
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT
  use ft_kernels_ref, only: ft_argmax_f32_ref
  use ft_rng, only: ft_rng_t, ft_rng_uniform_f32, ft_rng_gumbel_f32
  implicit none
  private

  public :: ft_sampler_params_t, ft_sampler_default, ft_sample_next_token

  type :: ft_sampler_params_t
    real(real32) :: temperature = 0.0_real32       ! <= 0 means exact greedy argmax
    integer      :: top_k = 40                     ! 0 or >= V disables top-k
    real(real32) :: top_p = 0.95_real32            ! (0, 1]; 1.0 disables nucleus
    real(real32) :: min_p = 0.0_real32             ! [0, 1]; 0.0 disables min-p
    real(real32) :: repeat_penalty = 1.0_real32    ! 1.0 disables multiplicative penalty
    real(real32) :: presence_penalty = 0.0_real32  ! 0.0 disables additive presence penalty
    real(real32) :: frequency_penalty = 0.0_real32 ! 0.0 disables count-scaled frequency penalty
    integer      :: repeat_last_n = 64
    logical      :: use_gumbel = .false.           ! false = inverse-CDF, true = Gumbel-max
  end type ft_sampler_params_t

contains

  pure function ft_sampler_default() result(p)
    type(ft_sampler_params_t) :: p
    p%temperature       = 0.0_real32
    p%top_k             = 40
    p%top_p             = 0.95_real32
    p%min_p             = 0.0_real32
    p%repeat_penalty    = 1.0_real32
    p%presence_penalty  = 0.0_real32
    p%frequency_penalty = 0.0_real32
    p%repeat_last_n     = 64
    p%use_gumbel        = .false.
  end function ft_sampler_default

  !> Stable bottom-up merge sort of 1-based token indices by (probs DESC, id ASC).
  !> Worst-case O(n log n) with zero recursion and zero quicksort pivot pathology.
  pure subroutine sort_desc_stable(idx, tmp, probs, n)
    integer(int32), contiguous, intent(inout) :: idx(:), tmp(:)
    real(real32), contiguous, intent(in) :: probs(:)
    integer, intent(in) :: n
    integer :: width, lo, mid, hi, i, j, k
    logical :: take_left

    width = 1
    do while (width < n)
      lo = 1
      do while (lo <= n)
        mid = min(lo + width - 1, n)
        hi  = min(lo + 2 * width - 1, n)
        i = lo
        j = mid + 1
        k = lo
        do while (i <= mid .and. j <= hi)
          if (probs(idx(i)) > probs(idx(j))) then
            take_left = .true.
          else if (probs(idx(i)) < probs(idx(j))) then
            take_left = .false.
          else
            take_left = (idx(i) < idx(j))
          end if
          if (take_left) then
            tmp(k) = idx(i)
            i = i + 1
          else
            tmp(k) = idx(j)
            j = j + 1
          end if
          k = k + 1
        end do
        do while (i <= mid)
          tmp(k) = idx(i); i = i + 1; k = k + 1
        end do
        do while (j <= hi)
          tmp(k) = idx(j); j = j + 1; k = k + 1
        end do
        lo = lo + 2 * width
      end do
      idx(1:n) = tmp(1:n)
      width = width * 2
    end do
  end subroutine sort_desc_stable

  !> Sample the next 0-based token ID from logits(1:n_vocab).
  subroutine ft_sample_next_token(logits, n_vocab, params, rng, token_id, status, &
                                  recent_ids, n_recent)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n_vocab
    type(ft_sampler_params_t), intent(in) :: params
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), intent(out) :: token_id
    type(ft_status_t), intent(out) :: status
    integer(int32), contiguous, intent(in), optional :: recent_ids(:)
    integer, intent(in), optional :: n_recent
    real(real32), allocatable :: work(:), probs(:)
    integer(int32), allocatable :: idx(:), tmp(:)
    integer :: i, k, n_rec, start_rec, n_cand, n_keep, t1
    integer(int32) :: best_id, sec_id, rid
    real(real32) :: best_v, sec_v, vmax, inv_t, p_thresh, u, g, best_score, sc
    real(real64) :: sum_p, cum_p, target_p
    logical :: has_finite

    token_id = 0_int32
    if (n_vocab <= 0 .or. size(logits) < n_vocab) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "invalid n_vocab for sampler")
      return
    end if
    if (.not. ieee_is_finite(params%temperature) .or. params%temperature < 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "temperature must be finite and >= 0")
      return
    end if
    if (params%top_k < 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "top_k must be >= 0")
      return
    end if
    if (.not. ieee_is_finite(params%top_p) .or. params%top_p <= 0.0_real32 .or. params%top_p > 1.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "top_p must be in (0, 1]")
      return
    end if
    if (.not. ieee_is_finite(params%min_p) .or. params%min_p < 0.0_real32 .or. params%min_p > 1.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "min_p must be in [0, 1]")
      return
    end if
    if (.not. ieee_is_finite(params%repeat_penalty) .or. params%repeat_penalty <= 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "repeat_penalty must be finite and > 0")
      return
    end if
    if (.not. ieee_is_finite(params%presence_penalty) .or. &
        .not. ieee_is_finite(params%frequency_penalty)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "presence_penalty and frequency_penalty must be finite")
      return
    end if

    allocate (work(n_vocab))
    has_finite = .false.
    vmax = -huge(1.0_real32)
    do i = 1, n_vocab
      if (ieee_is_finite(logits(i))) then
        work(i) = logits(i)
        has_finite = .true.
      else
        work(i) = -huge(1.0_real32) * 0.5_real32
      end if
    end do
    if (.not. has_finite) then
      deallocate (work)
      status = ft_status_err(FT_ERR_FORMAT, "all logits are non-finite")
      return
    end if

    ! Apply repetition, presence, and frequency penalties within recent window
    if ((abs(params%repeat_penalty - 1.0_real32) > 0.0_real32 .or. &
         abs(params%presence_penalty) > 0.0_real32 .or. &
         abs(params%frequency_penalty) > 0.0_real32) .and. &
        present(recent_ids) .and. present(n_recent)) then
      n_rec = min(n_recent, size(recent_ids))
      if (n_rec > 0 .and. params%repeat_last_n > 0) then
        start_rec = max(1, n_rec - params%repeat_last_n + 1)
        allocate (idx(n_vocab))
        idx = 0_int32
        do i = start_rec, n_rec
          rid = recent_ids(i)
          if (rid >= 0_int32 .and. int(rid) < n_vocab) then
            t1 = int(rid) + 1
            idx(t1) = idx(t1) + 1_int32
          end if
        end do
        do i = start_rec, n_rec
          rid = recent_ids(i)
          if (rid >= 0_int32 .and. int(rid) < n_vocab) then
            t1 = int(rid) + 1
            if (idx(t1) > 0_int32) then
              if (abs(params%repeat_penalty - 1.0_real32) > 0.0_real32) then
                if (work(t1) > 0.0_real32) then
                  work(t1) = work(t1) / params%repeat_penalty
                else
                  work(t1) = work(t1) * params%repeat_penalty
                end if
              end if
              if (abs(params%presence_penalty) > 0.0_real32) then
                work(t1) = work(t1) - params%presence_penalty
              end if
              if (abs(params%frequency_penalty) > 0.0_real32) then
                work(t1) = work(t1) - params%frequency_penalty * real(idx(t1), real32)
              end if
              idx(t1) = 0_int32
            end if
          end if
        end do
        deallocate (idx)
      end if
    end if

    ! Exact greedy path (temperature == 0): lowest token ID wins exact ties
    if (params%temperature <= 0.0_real32) then
      call ft_argmax_f32_ref(work, n_vocab, best_id, best_v, sec_id, sec_v)
      token_id = best_id
      deallocate (work)
      status = ft_status_ok()
      return
    end if

    ! Temperature scaling + stable softmax in real64 (subtract max before /T to prevent Inf)
    inv_t = 1.0_real32 / params%temperature
    vmax = work(1)
    do i = 2, n_vocab
      if (work(i) > vmax) vmax = work(i)
    end do

    allocate (probs(n_vocab), idx(n_vocab), tmp(n_vocab))
    sum_p = 0.0_real64
    do i = 1, n_vocab
      sc = (work(i) - vmax) * inv_t
      if (sc < -88.0_real32) then
        probs(i) = 0.0_real32
      else
        probs(i) = exp(sc)
      end if
      sum_p = sum_p + real(probs(i), real64)
      idx(i) = int(i, int32)
    end do
    if (.not. (sum_p > 0.0_real64 .and. ieee_is_finite(sum_p))) then
      call ft_argmax_f32_ref(work, n_vocab, best_id, best_v, sec_id, sec_v)
      token_id = best_id
      deallocate (work, probs, idx, tmp)
      status = ft_status_ok()
      return
    end if
    do i = 1, n_vocab
      probs(i) = real(real(probs(i), real64) / sum_p, real32)
    end do

    ! Deterministic O(V log V) stable sort by (prob DESC, token_id ASC)
    call sort_desc_stable(idx, tmp, probs, n_vocab)

    ! 1. top_k filter
    if (params%top_k > 0 .and. params%top_k < n_vocab) then
      n_cand = params%top_k
    else
      n_cand = n_vocab
    end if

    ! 2. min_p filter (relative to top probability probs(idx(1)), always keep >= 1)
    if (params%min_p > 0.0_real32 .and. n_cand > 1) then
      p_thresh = params%min_p * probs(idx(1))
      n_keep = 1
      do k = 2, n_cand
        if (probs(idx(k)) >= p_thresh) then
          n_keep = k
        else
          exit
        end if
      end do
      n_cand = n_keep
    end if

    ! 3. top_p (nucleus) filter (smallest prefix with cumulative prob >= top_p)
    if (params%top_p < 1.0_real32 .and. n_cand > 1) then
      cum_p = 0.0_real64
      n_keep = n_cand
      do k = 1, n_cand
        cum_p = cum_p + real(probs(idx(k)), real64)
        if (cum_p >= real(params%top_p, real64)) then
          n_keep = k
          exit
        end if
      end do
      n_cand = max(1, n_keep)
    end if

    ! 4. Draw from the filtered candidate distribution
    if (n_cand == 1) then
      token_id = idx(1) - 1_int32
    else if (params%use_gumbel) then
      best_id = idx(1) - 1_int32
      best_score = -huge(1.0_real32)
      do k = 1, n_cand
        call ft_rng_gumbel_f32(rng, g)
        if (probs(idx(k)) > 0.0_real32) then
          sc = log(probs(idx(k))) + g
        else
          sc = -huge(1.0_real32) * 0.5_real32
        end if
        if (k == 1 .or. sc > best_score .or. &
            ((.not. (sc < best_score)) .and. (idx(k) - 1_int32) < best_id)) then
          best_score = sc
          best_id = idx(k) - 1_int32
        end if
      end do
      token_id = best_id
    else
      sum_p = 0.0_real64
      do k = 1, n_cand
        sum_p = sum_p + real(probs(idx(k)), real64)
      end do
      call ft_rng_uniform_f32(rng, u)
      target_p = real(u, real64) * sum_p
      cum_p = 0.0_real64
      token_id = idx(n_cand) - 1_int32
      do k = 1, n_cand
        cum_p = cum_p + real(probs(idx(k)), real64)
        if (cum_p > target_p) then
          token_id = idx(k) - 1_int32
          exit
        end if
      end do
    end if

    deallocate (work, probs, idx, tmp)
    status = ft_status_ok()
  end subroutine ft_sample_next_token

end module ft_sampler
