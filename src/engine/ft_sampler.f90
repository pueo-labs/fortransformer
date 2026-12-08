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
    ! Wave 17: DRY (Don't Repeat Yourself) sequence-aware n-gram anti-repetition
    real(real32) :: dry_multiplier = 0.0_real32    ! <= 0 disables DRY
    real(real32) :: dry_base = 1.75_real32         ! exponential base >= 1.0
    integer      :: dry_allowed_length = 2         ! n-grams <= allowed_length untouched
    integer      :: dry_penalty_last_n = 256       ! lookback tokens in recent_ids
    ! Wave 17: XTC (Exclusionary Top-Choice) anti-cliche sampler
    real(real32) :: xtc_probability = 0.0_real32   ! [0, 1]; 0 disables XTC
    real(real32) :: xtc_threshold = 0.1_real32     ! (0, 0.5]
    ! Wave 17: Top-N-Sigma (temperature-invariant statistical logit truncation)
    real(real32) :: top_n_sigma = 0.0_real32       ! <= 0 disables; e.g. 1.0..2.0
    ! Wave 17: Locally Typical Sampling (information-theoretic entropy filter)
    real(real32) :: typical_p = 1.0_real32         ! (0, 1]; 1.0 disables typical-p
    ! Wave 17: Mirostat v2 feedback-control surprise regulator
    real(real32) :: mirostat_tau = 0.0_real32      ! <= 0 disables; e.g. 5.0
    real(real32) :: mirostat_eta = 0.1_real32      ! learning rate > 0
    ! Wave 17: Per-token additive logit bias (0-based token IDs)
    integer(int32), allocatable :: bias_ids(:)
    real(real32), allocatable   :: bias_vals(:)
  end type ft_sampler_params_t

contains

  pure function ft_sampler_default() result(p)
    type(ft_sampler_params_t) :: p
    p%temperature        = 0.0_real32
    p%top_k              = 40
    p%top_p              = 0.95_real32
    p%min_p              = 0.0_real32
    p%repeat_penalty     = 1.0_real32
    p%presence_penalty   = 0.0_real32
    p%frequency_penalty  = 0.0_real32
    p%repeat_last_n      = 64
    p%use_gumbel         = .false.
    p%dry_multiplier     = 0.0_real32
    p%dry_base           = 1.75_real32
    p%dry_allowed_length = 2
    p%dry_penalty_last_n = 256
    p%xtc_probability    = 0.0_real32
    p%xtc_threshold      = 0.1_real32
    p%top_n_sigma        = 0.0_real32
    p%typical_p          = 1.0_real32
    p%mirostat_tau       = 0.0_real32
    p%mirostat_eta       = 0.1_real32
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
                                  recent_ids, n_recent, mirostat_mu)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n_vocab
    type(ft_sampler_params_t), intent(in) :: params
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), intent(out) :: token_id
    type(ft_status_t), intent(out) :: status
    integer(int32), contiguous, intent(in), optional :: recent_ids(:)
    integer, intent(in), optional :: n_recent
    real(real32), intent(inout), optional :: mirostat_mu
    real(real32), allocatable :: work(:), probs(:), typ_score(:)
    integer(int32), allocatable :: idx(:), tmp(:), dry_max_len(:)
    integer :: i, j, k, m, n_rec, start_rec, n_cand, n_keep, t1, n_bias, n_above, match_len, n_fin
    integer(int32) :: best_id, sec_id, rid, next_tok
    real(real32) :: best_v, sec_v, vmax, inv_t, p_thresh, u, g, best_score, sc, mu_cur, sig_thresh
    real(real64) :: sum_p, cum_p, target_p, dry_pen, mean_l, var_l, sigma_l, entropy_h, p_val, surp
    real(real64), parameter :: INV_LN2 = 1.44269504088896340735992468100189_real64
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
    if (.not. ieee_is_finite(params%dry_multiplier) .or. params%dry_multiplier < 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "dry_multiplier must be finite and >= 0")
      return
    end if
    if (.not. ieee_is_finite(params%dry_base) .or. params%dry_base < 1.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "dry_base must be finite and >= 1.0")
      return
    end if
    if (params%dry_allowed_length < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "dry_allowed_length must be >= 1")
      return
    end if
    if (.not. ieee_is_finite(params%xtc_probability) .or. &
        params%xtc_probability < 0.0_real32 .or. params%xtc_probability > 1.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "xtc_probability must be in [0, 1]")
      return
    end if
    if (.not. ieee_is_finite(params%xtc_threshold) .or. &
        params%xtc_threshold <= 0.0_real32 .or. params%xtc_threshold > 0.5_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "xtc_threshold must be in (0, 0.5]")
      return
    end if
    if (.not. ieee_is_finite(params%top_n_sigma) .or. params%top_n_sigma < 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "top_n_sigma must be finite and >= 0")
      return
    end if
    if (.not. ieee_is_finite(params%typical_p) .or. &
        params%typical_p <= 0.0_real32 .or. params%typical_p > 1.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "typical_p must be in (0, 1]")
      return
    end if
    if (.not. ieee_is_finite(params%mirostat_tau) .or. params%mirostat_tau < 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "mirostat_tau must be finite and >= 0")
      return
    end if
    if (.not. ieee_is_finite(params%mirostat_eta) .or. params%mirostat_eta <= 0.0_real32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "mirostat_eta must be finite and > 0")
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
              if (work(t1) > -1.0e30_real32) then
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
              end if
              idx(t1) = 0_int32
            end if
          end if
        end do
        deallocate (idx)
      end if
    end if

    ! Wave 17: DRY (Don't Repeat Yourself) sequence-aware n-gram anti-repetition penalty
    if (params%dry_multiplier > 0.0_real32 .and. &
        present(recent_ids) .and. present(n_recent)) then
      n_rec = min(n_recent, size(recent_ids))
      if (n_rec >= params%dry_allowed_length .and. params%dry_penalty_last_n > 0) then
        start_rec = max(1, n_rec - params%dry_penalty_last_n + 1)
        allocate (dry_max_len(n_vocab))
        dry_max_len = 0_int32
        do j = start_rec, n_rec - 1
          if (recent_ids(j) /= recent_ids(n_rec)) cycle
          match_len = 1
          m = 1
          do
            if (j - m < start_rec .or. n_rec - m < 1) exit
            if (recent_ids(j - m) /= recent_ids(n_rec - m)) exit
            match_len = match_len + 1
            m = m + 1
          end do
          if (match_len >= params%dry_allowed_length) then
            next_tok = recent_ids(j + 1)
            if (next_tok >= 0_int32 .and. int(next_tok) < n_vocab) then
              t1 = int(next_tok) + 1
              if (int(match_len, int32) > dry_max_len(t1)) then
                dry_max_len(t1) = int(match_len, int32)
              end if
            end if
          end if
        end do
        do i = 1, n_vocab
          if (dry_max_len(i) >= int(params%dry_allowed_length, int32)) then
            dry_pen = real(params%dry_multiplier, real64) * &
                      (real(params%dry_base, real64) ** &
                       real(int(dry_max_len(i)) - params%dry_allowed_length, real64))
            if (dry_pen > 1.0e6_real64 .or. .not. ieee_is_finite(dry_pen)) dry_pen = 1.0e6_real64
            work(i) = work(i) - real(dry_pen, real32)
          end if
        end do
        deallocate (dry_max_len)
      end if
    end if

    ! Wave 17: Per-token additive logit bias (0-based token IDs)
    if (allocated(params%bias_ids) .and. allocated(params%bias_vals)) then
      n_bias = min(size(params%bias_ids), size(params%bias_vals))
      do i = 1, n_bias
        rid = params%bias_ids(i)
        if (rid >= 0_int32 .and. int(rid) < n_vocab) then
          if (ieee_is_finite(params%bias_vals(i))) then
            work(int(rid) + 1) = work(int(rid) + 1) + params%bias_vals(i)
          end if
        end if
      end do
    end if

    ! Exact greedy path (temperature <= tiny): lowest token ID wins exact ties
    if (params%temperature <= tiny(1.0_real32)) then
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

    ! Wave 17: Top-N-Sigma (temperature-invariant pre-softmax statistical logit truncation)
    if (params%top_n_sigma > 0.0_real32 .and. n_vocab > 1) then
      mean_l = 0.0_real64
      n_fin = 0
      do i = 1, n_vocab
        if (work(i) > -1.0e30_real32) then
          mean_l = mean_l + real(work(i), real64)
          n_fin = n_fin + 1
        end if
      end do
      if (n_fin > 1) then
        mean_l = mean_l / real(n_fin, real64)
        var_l = 0.0_real64
        do i = 1, n_vocab
          if (work(i) > -1.0e30_real32) then
            var_l = var_l + (real(work(i), real64) - mean_l) ** 2
          end if
        end do
        sigma_l = sqrt(var_l / real(n_fin, real64))
        if (sigma_l > 0.0_real64) then
          sig_thresh = real(real(vmax, real64) - real(params%top_n_sigma, real64) * sigma_l, real32)
          do i = 1, n_vocab
            if (work(i) < sig_thresh) work(i) = -huge(1.0_real32) * 0.5_real32
          end do
        end if
      end if
    end if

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

    ! 1b. Wave 17 Locally Typical Sampling (typical_p): rank candidates by closeness
    !     of surprisal (-ln p) to conditional Shannon entropy H(p).
    if (params%typical_p < 1.0_real32 .and. n_cand > 1) then
      sum_p = 0.0_real64
      do k = 1, n_cand
        sum_p = sum_p + real(probs(idx(k)), real64)
      end do
      if (sum_p > 0.0_real64) then
        entropy_h = 0.0_real64
        do k = 1, n_cand
          p_val = real(probs(idx(k)), real64) / sum_p
          if (p_val > 1.0e-30_real64) entropy_h = entropy_h - p_val * log(p_val)
        end do
        allocate (typ_score(n_vocab))
        typ_score = -huge(1.0_real32)
        do k = 1, n_cand
          p_val = real(probs(idx(k)), real64) / sum_p
          if (p_val > 1.0e-30_real64) then
            ! Negated distance so sort_desc_stable orders closest-to-entropy first
            typ_score(idx(k)) = real(-abs((-log(p_val)) - entropy_h), real32)
          else
            typ_score(idx(k)) = -huge(1.0_real32) * 0.5_real32
          end if
        end do
        call sort_desc_stable(idx, tmp, typ_score, n_cand)
        deallocate (typ_score)
        cum_p = 0.0_real64
        n_keep = n_cand
        do k = 1, n_cand
          cum_p = cum_p + real(probs(idx(k)), real64) / sum_p
          if (cum_p >= real(params%typical_p, real64)) then
            n_keep = k
            exit
          end if
        end do
        n_cand = max(1, n_keep)
        ! Restore descending probability order for downstream min_p/top_p/xtc
        call sort_desc_stable(idx, tmp, probs, n_cand)
      end if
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

    ! 3b. Wave 17 XTC (Exclusionary Top-Choice) sampler: with probability xtc_probability,
    !     exclude all top tokens with prob >= xtc_threshold EXCEPT the lowest qualifying one
    !     (always preserving coherence when >= 2 tokens exceed threshold).
    if (params%xtc_probability > 0.0_real32 .and. n_cand >= 2) then
      n_above = 0
      do k = 1, n_cand
        if (probs(idx(k)) >= params%xtc_threshold) then
          n_above = k
        else
          exit
        end if
      end do
      if (n_above >= 2) then
        call ft_rng_uniform_f32(rng, u)
        if (u < params%xtc_probability) then
          n_keep = n_cand - (n_above - 1)
          do k = 1, n_keep
            idx(k) = idx(k + n_above - 1)
          end do
          n_cand = n_keep
        end if
      end if
    end if

    ! 3c. Wave 17 Mirostat v2 feedback-control surprise truncation (-log2(p) <= mu)
    if (params%mirostat_tau > 0.0_real32 .and. n_cand > 1) then
      if (present(mirostat_mu)) then
        if (ieee_is_finite(mirostat_mu)) then
          mu_cur = mirostat_mu
        else
          mu_cur = 2.0_real32 * params%mirostat_tau
          mirostat_mu = mu_cur
        end if
      else
        mu_cur = 2.0_real32 * params%mirostat_tau
      end if
      n_keep = 1
      do k = 2, n_cand
        p_val = real(probs(idx(k)), real64)
        if (p_val > 1.0e-30_real64) then
          surp = -log(p_val) * INV_LN2
          if (surp <= real(mu_cur, real64)) then
            n_keep = k
          else
            exit
          end if
        else
          exit
        end if
      end do
      n_cand = n_keep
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

    ! Mirostat v2 mu feedback update: mu <- mu - eta * (surprisal(token_id) - tau)
    if (params%mirostat_tau > 0.0_real32 .and. present(mirostat_mu)) then
      sum_p = 0.0_real64
      do k = 1, n_cand
        sum_p = sum_p + real(probs(idx(k)), real64)
      end do
      p_val = max(1.0e-30_real64, real(probs(int(token_id) + 1), real64) / max(sum_p, 1.0e-30_real64))
      surp = -log(p_val) * INV_LN2
      if (.not. ieee_is_finite(mirostat_mu)) mirostat_mu = 2.0_real32 * params%mirostat_tau
      mirostat_mu = mirostat_mu - params%mirostat_eta * real(surp - real(params%mirostat_tau, real64), real32)
    end if

    deallocate (work, probs, idx, tmp)
    status = ft_status_ok()
  end subroutine ft_sample_next_token

end module ft_sampler
