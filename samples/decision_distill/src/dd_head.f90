!> Private reference implementation of the capped linear softmax decision head
!> extended to accept normalized soft-target class distributions (Issue #183).
!>
!> All centering, L2 normalization, max-shifted log-sum-exp, forward KL loss,
!> and gradient accumulation use binary64 arithmetic. Base transformer weights
!> are never modified.
module dd_head
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int8, int32, int64, real32, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                            FT_ERR_INVALID_ARG, FT_ERR_LIMIT, &
                            ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update, &
                            ft_sha256_update_str, ft_sha256_final
  implicit none
  private

  integer, parameter, public :: DD_MAX_CLASSES = 64
  integer, parameter, public :: DD_MAX_FEATURES = 16384
  integer, parameter, public :: DD_MAX_OBS = 4096
  integer(int64), parameter, public :: DD_MAX_WORK = 8388608_int64
  integer, parameter, public :: DD_MAX_STEPS = 2000
  integer, parameter, public :: DD_DEFAULT_STEPS = 160
  real(real64), parameter, public :: DD_DEFAULT_LR = 1.0_real64
  real(real64), parameter, public :: DD_DEFAULT_L2 = 0.001_real64
  real(real64), parameter, public :: DD_PROB_SUM_TOL = 1.0e-6_real64

  ! A squared regularized gradient is fourth order in input magnitude.
  ! Reserve headroom for the full reduction, perturbations and anchor terms.
  real(real64), parameter :: fit_bound = sqrt(sqrt(huge(1.0_real64) / real(DD_MAX_WORK,real64))) / 4

  type, public :: dd_head_t
    real(real64), allocatable :: center(:)
    real(real64), allocatable :: weight(:,:)
    real(real64), allocatable :: bias(:)
    character(len=64), allocatable :: names(:)
    character(len=64) :: base_digest = ""
    integer :: version = 0
    logical :: ready = .false.
  end type dd_head_t

  type, public :: dd_result_t
    integer :: n_classes = 0
    integer :: winner = 0
    integer :: selected = 0
    character(len=64) :: label = ""
    character(len=16) :: reason = "unscored"
    real(real64) :: probabilities(DD_MAX_CLASSES) = 0.0_real64
    real(real64) :: confidence = 0.0_real64
    real(real64) :: margin = 0.0_real64
    real(real64) :: menu_mass = 0.0_real64
  end type dd_result_t

  type, public :: dd_fit_config_t
    integer :: steps = DD_DEFAULT_STEPS
    real(real64) :: lr = DD_DEFAULT_LR
    real(real64) :: l2 = DD_DEFAULT_L2
    real(real64) :: anchor_l2 = 0.0_real64
    logical :: keep_center = .false.
  end type dd_fit_config_t

  type, public :: dd_fit_stats_t
    real(real64) :: initial_loss = 0.0_real64
    real(real64) :: final_loss = 0.0_real64
    real(real64) :: final_kl = 0.0_real64
    real(real64) :: grad_norm = 0.0_real64
    integer(int64) :: peak_bytes = 0_int64
    character(len=64) :: head_digest = ""
  end type dd_fit_stats_t

  type, public :: dd_grad_check_t
    real(real64) :: max_abs_err = 0.0_real64
    real(real64) :: max_rel_err = 0.0_real64
    integer :: n_checked = 0
    logical :: passed = .false.
  end type dd_grad_check_t

  type, public :: dd_snapshot_t
    integer :: version = 0
    character(len=64) :: base_digest = ""
    character(len=64) :: head_digest = ""
    type(dd_head_t) :: head
    logical :: valid = .false.
  end type dd_snapshot_t

  public :: dd_validate_names
  public :: dd_align_soft_targets
  public :: dd_one_hot_targets
  public :: dd_loss_and_grad
  public :: dd_check_gradients
  public :: dd_head_fit_soft
  public :: dd_head_predict
  public :: dd_head_digest
  public :: dd_snapshot_capture
  public :: dd_snapshot_rollback

contains

  !> Validate 2 to 64 unique visible-ASCII class identifiers without spaces.
  subroutine dd_validate_names(names, st)
    character(len=*), intent(in) :: names(:)
    type(ft_status_t), intent(out) :: st
    integer :: i, j, k, nlen, ccode

    st = ft_status_err(FT_ERR_INVALID_ARG, "expected 2 to 64 unique class names")
    if (size(names, kind=int64) < 2_int64 .or. &
        size(names, kind=int64) > int(DD_MAX_CLASSES, int64) .or. &
        len(names, kind=int64) > 256_int64) return

    k = size(names)
    do i = 1, k
      nlen = len_trim(names(i))
      if (nlen == 0 .or. nlen > 64) return
      do j = 1, nlen
        ccode = iachar(names(i)(j:j))
        if (ccode < 33 .or. ccode > 126) return
      end do
      do j = 1, i - 1
        if (trim(names(j)) == trim(names(i))) return
      end do
    end do
    st = ft_status_ok()
  end subroutine dd_validate_names

  !> Normalize a binary64 feature vector to unit Euclidean length (zero stays zero).
  pure subroutine normalize_vec(v)
    real(real64), intent(inout) :: v(:)
    real(real64) :: mag
    integer :: i

    mag = 0.0_real64
    do i = 1, size(v)
      mag = mag + v(i) * v(i)
    end do
    mag = sqrt(mag)
    if (mag > 0.0_real64) then
      do i = 1, size(v)
        v(i) = v(i) / mag
      end do
    end if
  end subroutine normalize_vec

  !> Max-shifted log-softmax and probabilities in binary64.
  pure subroutine log_softmax_vec(z, log_p, p)
    real(real64), intent(in) :: z(:)
    real(real64), intent(out) :: log_p(:), p(:)
    real(real64) :: peak, denom, log_denom, correction, term, updated
    integer :: j, k

    k = size(z)
    peak = z(1)
    do j = 2, k
      if (z(j) > peak) peak = z(j)
    end do
    ! Compensate the sum when the largest term precedes many small ones.
    denom = 0.0_real64
    correction = 0.0_real64
    do j = 1, k
      term = exp(z(j) - peak) - correction
      updated = denom + term
      correction = (updated - denom) - term
      denom = updated
    end do
    ! Restoring a large common offset can round away the entire normalizer.
    log_denom = log(denom)
    do j = 1, k
      log_p(j) = (z(j) - peak) - log_denom
      p(j) = exp(log_p(j))
    end do
  end subroutine log_softmax_vec

  !> Validate and explicitly align teacher soft-target distributions to target class names.
  subroutine dd_align_soft_targets(src_probs, src_names, dst_names, aligned_probs, st)
    real(real64), intent(in) :: src_probs(:,:)
    character(len=*), intent(in) :: src_names(:), dst_names(:)
    real(real64), allocatable, intent(out) :: aligned_probs(:,:)
    type(ft_status_t), intent(out) :: st
    integer :: k, n, i, j, src_idx, perm(DD_MAX_CLASSES), rc
    real(real64) :: col_sum, val

    call dd_validate_names(src_names, st)
    if (.not. ft_is_ok(st)) return
    call dd_validate_names(dst_names, st)
    if (.not. ft_is_ok(st)) return

    k = size(dst_names)
    if (size(src_names) /= k) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "teacher and target class counts differ")
      return
    end if
    if (size(src_probs, 1, kind=int64) /= int(k, int64)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "soft-target row count does not match class count")
      return
    end if
    if (size(src_probs, 2, kind=int64) < 1_int64 .or. &
        size(src_probs, 2, kind=int64) > int(DD_MAX_OBS, int64)) then
      st = ft_status_err(FT_ERR_LIMIT, "soft-target observation count out of bounds")
      return
    end if
    n = size(src_probs, 2)

    perm = 0
    do j = 1, k
      src_idx = 0
      do i = 1, k
        if (trim(src_names(i)) == trim(dst_names(j))) then
          src_idx = i
          exit
        end if
      end do
      if (src_idx == 0) then
        st = ft_status_err(FT_ERR_INVALID_ARG, "missing class in teacher distribution alignment")
        return
      end if
      perm(j) = src_idx
    end do

    allocate(aligned_probs(k, n), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate aligned soft targets")
      return
    end if

    do i = 1, n
      col_sum = 0.0_real64
      do j = 1, k
        val = src_probs(perm(j), i)
        if (.not. ieee_is_finite(val)) then
          deallocate(aligned_probs)
          st = ft_status_err(FT_ERR_INVALID_ARG, "non-finite soft-target probability")
          return
        end if
        if (val < 0.0_real64 .or. val > 1.0_real64) then
          deallocate(aligned_probs)
          st = ft_status_err(FT_ERR_INVALID_ARG, "soft-target probability outside [0, 1]")
          return
        end if
        aligned_probs(j, i) = val
        col_sum = col_sum + val
      end do
      if (col_sum <= 0.0_real64 .or. abs(col_sum - 1.0_real64) > DD_PROB_SUM_TOL) then
        deallocate(aligned_probs)
        st = ft_status_err(FT_ERR_INVALID_ARG, "soft-target distribution is not normalized")
        return
      end if
      do j = 1, k
        aligned_probs(j, i) = aligned_probs(j, i) / col_sum
      end do
    end do

    st = ft_status_ok()
  end subroutine dd_align_soft_targets

  !> Build exact one-hot binary64 soft-target columns from one-based integer targets.
  subroutine dd_one_hot_targets(targets, k, soft_targets, st, require_all)
    integer, intent(in) :: targets(:), k
    real(real64), allocatable, intent(out) :: soft_targets(:,:)
    type(ft_status_t), intent(out) :: st
    logical, intent(in), optional :: require_all
    logical :: check_all
    integer :: n, i, j, rc

    check_all = .false.
    if (present(require_all)) check_all = require_all

    if (k < 2 .or. k > DD_MAX_CLASSES) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "invalid class count for one-hot targets")
      return
    end if
    if (size(targets, kind=int64) < 1_int64 .or. &
        size(targets, kind=int64) > int(DD_MAX_OBS, int64)) then
      st = ft_status_err(FT_ERR_LIMIT, "one-hot target count out of bounds")
      return
    end if
    n = size(targets)
    do i = 1, n
      if (targets(i) < 1 .or. targets(i) > k) then
        st = ft_status_err(FT_ERR_INVALID_ARG, "class target out of range")
        return
      end if
    end do
    if (check_all) then
      do j = 1, k
        if (.not. any(targets == j)) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "missing class in one-hot targets")
          return
        end if
      end do
    end if

    allocate(soft_targets(k, n), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate one-hot targets")
      return
    end if
    soft_targets = 0.0_real64
    do i = 1, n
      soft_targets(targets(i), i) = 1.0_real64
    end do
    st = ft_status_ok()
  end subroutine dd_one_hot_targets

  ! Both fitting and central differences must evaluate the same objective.
  ! For column mass s the raw derivative is s*p-q. The kernel uses p-q.
  subroutine normalized_targets(q, normalized, st)
    real(real64), intent(in) :: q(:,:)
    real(real64), allocatable, intent(out) :: normalized(:,:)
    type(ft_status_t), intent(out) :: st
    real(real64) :: mass
    integer :: i, j, rc

    st = ft_status_err(FT_ERR_INVALID_ARG, "invalid soft-target probability")
    if (.not. all(ieee_is_finite(q))) return
    if (any(q < 0.0_real64) .or. any(q > 1.0_real64)) return
    allocate(normalized(size(q,1),size(q,2)),stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate normalized targets")
      return
    end if
    do i = 1, size(q,2)
      mass = 0.0_real64
      do j = 1, size(q,1)
        mass = mass + q(j,i)
      end do
      if (abs(mass - 1.0_real64) > DD_PROB_SUM_TOL) then
        deallocate(normalized)
        st = ft_status_err(FT_ERR_INVALID_ARG, "unnormalized soft-target column")
        return
      end if
      normalized(:,i) = q(:,i) / mass
    end do
    st = ft_status_ok()
  end subroutine normalized_targets

  !> Low-level kernel for bounded arrays and normalized target columns.
  !> Evaluate mean forward cross-entropy loss, forward KL divergence, and analytic
  !> binary64 gradients with optional L2 and anchor regularization.
  pure subroutine dd_loss_and_grad(features, soft_targets, weight, bias, l2, &
                                   loss, kl_div, grad_w, grad_b, &
                                   anchor_w, anchor_b, anchor_l2)
    real(real64), intent(in) :: features(:,:), soft_targets(:,:)
    real(real64), intent(in) :: weight(:,:), bias(:), l2
    real(real64), intent(out) :: loss, kl_div, grad_w(:,:), grad_b(:)
    real(real64), intent(in), optional :: anchor_w(:,:), anchor_b(:), anchor_l2
    real(real64) :: z(DD_MAX_CLASSES), log_p(DD_MAX_CLASSES), p(DD_MAX_CLASSES)
    real(real64) :: inv_n, nll_sum, kl_sum, reg_sum, anc_sum, diff, qval, dotv, delta
    real(real64) :: al2
    integer :: d, n, k, i, j, m
    logical :: use_anchor

    d = size(features, 1)
    n = size(features, 2)
    k = size(bias)
    inv_n = 1.0_real64 / real(n, real64)

    use_anchor = .false.
    al2 = 0.0_real64
    if (present(anchor_w) .and. present(anchor_b) .and. present(anchor_l2)) then
      if (anchor_l2 > 0.0_real64) then
        use_anchor = .true.
        al2 = anchor_l2
      end if
    end if

    grad_w = 0.0_real64
    grad_b = 0.0_real64
    nll_sum = 0.0_real64
    kl_sum = 0.0_real64

    do i = 1, n
      do j = 1, k
        dotv = bias(j)
        do m = 1, d
          dotv = dotv + weight(m, j) * features(m, i)
        end do
        z(j) = dotv
      end do
      call log_softmax_vec(z(:k), log_p(:k), p(:k))
      do j = 1, k
        qval = soft_targets(j, i)
        if (qval > 0.0_real64) then
          nll_sum = nll_sum - qval * log_p(j)
          kl_sum = kl_sum + qval * (log(qval) - log_p(j))
        end if
        diff = p(j) - qval
        grad_b(j) = grad_b(j) + diff
        do m = 1, d
          grad_w(m, j) = grad_w(m, j) + diff * features(m, i)
        end do
      end do
    end do

    reg_sum = 0.0_real64
    anc_sum = 0.0_real64
    do j = 1, k
      grad_b(j) = grad_b(j) * inv_n
      if (use_anchor) then
        delta = bias(j) - anchor_b(j)
        anc_sum = anc_sum + delta * delta
        grad_b(j) = grad_b(j) + al2 * delta
      end if
      do m = 1, d
        reg_sum = reg_sum + weight(m, j) * weight(m, j)
        grad_w(m, j) = grad_w(m, j) * inv_n + l2 * weight(m, j)
        if (use_anchor) then
          delta = weight(m, j) - anchor_w(m, j)
          anc_sum = anc_sum + delta * delta
          grad_w(m, j) = grad_w(m, j) + al2 * delta
        end if
      end do
    end do

    loss = nll_sum * inv_n + 0.5_real64 * l2 * reg_sum + 0.5_real64 * al2 * anc_sum
    kl_div = max(0.0_real64, kl_sum * inv_n)
  end subroutine dd_loss_and_grad

  !> Central finite-difference check over every weight and bias entry.
  subroutine dd_check_gradients(features, soft_targets, weight, bias, l2, eps, &
                                report, st, anchor_w, anchor_b, anchor_l2, &
                                abs_tol, rel_tol)
    real(real64), intent(in) :: features(:,:), soft_targets(:,:)
    real(real64), intent(in) :: weight(:,:), bias(:), l2, eps
    type(dd_grad_check_t), intent(out) :: report
    type(ft_status_t), intent(out) :: st
    real(real64), intent(in), optional :: anchor_w(:,:), anchor_b(:), anchor_l2
    real(real64), intent(in), optional :: abs_tol, rel_tol
    real(real64), allocatable :: w_tmp(:,:), b_tmp(:), gw(:,:), gb(:), gw_unused(:,:), gb_unused(:)
    real(real64) :: loss0, kl0, loss_p, loss_m, kl_tmp, fd, aerr, rerr, denom
    real(real64) :: max_a, max_r
    integer :: d, k, m, j, rc
    real(real64), allocatable :: norm_q(:,:)

    report = dd_grad_check_t()
    max_a = 1.0e-7_real64
    max_r = 1.0e-6_real64
    if (present(abs_tol)) max_a = abs_tol
    if (present(rel_tol)) max_r = rel_tol

    st = ft_status_err(FT_ERR_INVALID_ARG, "invalid gradient check parameters")
    if (.not. ieee_is_finite(eps) .or. .not. ieee_is_finite(l2)) return
    if (.not. ieee_is_finite(max_a) .or. .not. ieee_is_finite(max_r)) return
    if (eps <= 0.0_real64 .or. min(l2, max_a, max_r) < 0.0_real64) return
    if (eps < 1.0_real64 / fit_bound .or. max(eps,l2) > fit_bound) return
    if (size(features,1,kind=int64) > DD_MAX_FEATURES .or. size(features,2,kind=int64) > DD_MAX_OBS .or. &
        size(bias,kind=int64) > DD_MAX_CLASSES) then
      st = ft_status_err(FT_ERR_LIMIT, "gradient check dimensions exceed decision limits")
      return
    end if
    d = size(features, 1)
    k = size(bias)
    st = ft_status_err(FT_ERR_INVALID_ARG, "invalid gradient check dimensions")
    if (d < 1 .or. k < 2 .or. size(features,2) == 0) return
    if (size(weight,1,kind=int64) /= d .or. size(weight,2,kind=int64) /= k) return
    if (size(soft_targets,1,kind=int64) /= k .or. size(soft_targets,2,kind=int64) /= size(features,2)) return
    if (int(d,int64)*k*size(features,2) > DD_MAX_WORK) then
      st = ft_status_err(FT_ERR_LIMIT, "gradient check batch exceeds decision limits")
      return
    end if
    st = ft_status_err(FT_ERR_INVALID_ARG, "invalid gradient check data")
    if (.not. all(ieee_is_finite(features)) .or. .not. all(ieee_is_finite(weight)) .or. &
        .not. all(ieee_is_finite(bias))) return
    if (any(abs(features) > fit_bound) .or. any(abs(weight) > fit_bound) .or. any(abs(bias) > fit_bound)) return
    if (present(anchor_l2)) then
      if (.not. ieee_is_finite(anchor_l2)) return
      if (anchor_l2 < 0.0_real64 .or. anchor_l2 > fit_bound) return
      if (anchor_l2 > 0.0_real64) then
        if (.not. present(anchor_w) .or. .not. present(anchor_b)) return
        if (size(anchor_w,1,kind=int64) /= d .or. size(anchor_w,2,kind=int64) /= k) return
        if (size(anchor_b,kind=int64) /= k) return
        if (.not. all(ieee_is_finite(anchor_w)) .or. .not. all(ieee_is_finite(anchor_b))) return
        if (any(abs(anchor_w) > fit_bound) .or. any(abs(anchor_b) > fit_bound)) return
      end if
    end if

    call normalized_targets(soft_targets, norm_q, st)
    if (.not. ft_is_ok(st)) return
    allocate(w_tmp(d, k), b_tmp(k), gw(d, k), gb(k), gw_unused(d, k), gb_unused(k), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate gradient check workspace")
      return
    end if

    w_tmp = weight
    b_tmp = bias
    call dd_loss_and_grad(features, norm_q, w_tmp, b_tmp, l2, loss0, kl0, gw, gb, &
                          anchor_w, anchor_b, anchor_l2)

    st = ft_status_err(FT_ERR_INVALID_ARG, "nonfinite or unresolved gradient check")
    if (.not. ieee_is_finite(loss0) .or. .not. all(ieee_is_finite(gw)) .or. .not. all(ieee_is_finite(gb))) return
    do j = 1, k
      do m = 1, d
        w_tmp(m, j) = weight(m, j) + eps
        if (w_tmp(m, j) <= weight(m, j)) return
        call dd_loss_and_grad(features, norm_q, w_tmp, b_tmp, l2, loss_p, kl_tmp, &
                              gw_unused, gb_unused, anchor_w, anchor_b, anchor_l2)
        w_tmp(m, j) = weight(m, j) - eps
        if (w_tmp(m, j) >= weight(m, j)) return
        call dd_loss_and_grad(features, norm_q, w_tmp, b_tmp, l2, loss_m, kl_tmp, &
                              gw_unused, gb_unused, anchor_w, anchor_b, anchor_l2)
        w_tmp(m, j) = weight(m, j)
        if (.not. ieee_is_finite(loss_p) .or. .not. ieee_is_finite(loss_m)) return
        fd = (loss_p - loss_m) / (2.0_real64 * eps)
        aerr = abs(gw(m, j) - fd)
        denom = max(1.0_real64, abs(gw(m, j)), abs(fd))
        if (.not. ieee_is_finite(aerr)) return
        rerr = aerr / denom
        if (aerr > report%max_abs_err) report%max_abs_err = aerr
        if (rerr > report%max_rel_err) report%max_rel_err = rerr
        report%n_checked = report%n_checked + 1
      end do
    end do

    do j = 1, k
      b_tmp(j) = bias(j) + eps
      if (b_tmp(j) <= bias(j)) return
      call dd_loss_and_grad(features, norm_q, w_tmp, b_tmp, l2, loss_p, kl_tmp, &
                            gw_unused, gb_unused, anchor_w, anchor_b, anchor_l2)
      b_tmp(j) = bias(j) - eps
      if (b_tmp(j) >= bias(j)) return
      call dd_loss_and_grad(features, norm_q, w_tmp, b_tmp, l2, loss_m, kl_tmp, &
                            gw_unused, gb_unused, anchor_w, anchor_b, anchor_l2)
      b_tmp(j) = bias(j)
      if (.not. ieee_is_finite(loss_p) .or. .not. ieee_is_finite(loss_m)) return
      fd = (loss_p - loss_m) / (2.0_real64 * eps)
      aerr = abs(gb(j) - fd)
      denom = max(1.0_real64, abs(gb(j)), abs(fd))
      if (.not. ieee_is_finite(aerr)) return
      rerr = aerr / denom
      if (aerr > report%max_abs_err) report%max_abs_err = aerr
      if (rerr > report%max_rel_err) report%max_rel_err = rerr
      report%n_checked = report%n_checked + 1
    end do

    report%passed = ieee_is_finite(report%max_abs_err) .and. &
                    ieee_is_finite(report%max_rel_err) .and. &
                    report%max_abs_err <= max_a .and. &
                    report%max_rel_err <= max_r
    st = ft_status_ok()
  end subroutine dd_check_gradients

  !> Append an IEEE binary64 value in canonical little-endian byte order to SHA-256.
  subroutine sha256_update_f64(ctx, x)
    type(ft_sha256_ctx_t), intent(inout) :: ctx
    real(real64), intent(in) :: x
    integer(int64) :: bits
    integer(int8) :: buf(8)
    integer :: b

    bits = transfer(x + 0.0_real64, 0_int64)
    do b = 0, 7
      buf(b + 1) = int(ibits(bits, b * 8, 8), int8)
    end do
    call ft_sha256_update(ctx, buf, 8_int64)
  end subroutine sha256_update_f64

  !> Compute a deterministic SHA-256 digest over a fitted decision head.
  function dd_head_digest(head) result(hex)
    type(dd_head_t), intent(in) :: head
    character(len=64) :: hex
    type(ft_sha256_ctx_t) :: ctx
    integer :: d, k, i, j

    hex = ""
    if (.not. valid_parameters(head)) return
    call ft_sha256_init(ctx)
    call ft_sha256_update_str(ctx, "dd_head_v1:")
    call ft_sha256_update_str(ctx, trim(head%base_digest))
    d = size(head%center)
    k = size(head%names)
    do j = 1, k
      call ft_sha256_update_str(ctx, "|" // trim(head%names(j)))
    end do
    do i = 1, d
      call sha256_update_f64(ctx, head%center(i))
    end do
    do j = 1, k
      do i = 1, d
        call sha256_update_f64(ctx, head%weight(i, j))
      end do
      call sha256_update_f64(ctx, head%bias(j))
    end do
    call ft_sha256_final(ctx, hex)
  end function dd_head_digest

  !> Public head components may have been modified since fitting.
  pure logical function valid_parameters(head) result(valid)
    type(dd_head_t), intent(in) :: head
    integer(int64) :: d, k

    valid = .false.
    if (.not. head%ready .or. head%version < 1) return
    if (.not. allocated(head%center) .or. .not. allocated(head%names) .or. &
        .not. allocated(head%bias) .or. .not. allocated(head%weight)) return
    d = size(head%center, kind=int64)
    k = size(head%names, kind=int64)
    if (d < 1 .or. d > DD_MAX_FEATURES .or. k < 2 .or. k > DD_MAX_CLASSES) return
    if (size(head%bias,kind=int64) /= k) return
    if (size(head%weight,1,kind=int64) /= d .or. size(head%weight,2,kind=int64) /= k) return
    if (lbound(head%center,1) /= 1 .or. lbound(head%names,1) /= 1 .or. &
        lbound(head%bias,1) /= 1 .or. any(lbound(head%weight) /= 1)) return
    if (.not. all(ieee_is_finite(head%center))) return
    ! A fitted center is an average of finite binary32 inputs.
    if (any(abs(head%center) > real(huge(1.0_real32),real64))) return
    valid = all(ieee_is_finite(head%bias)) .and. all(ieee_is_finite(head%weight))
  end function valid_parameters

  !> Fit or warm-start a capped linear softmax head against normalized soft targets.
  subroutine dd_head_fit_soft(head, x, soft_targets, names, st, cfg, &
                              init_head, base_digest, stats)
    type(dd_head_t), intent(out) :: head
    real(real32), intent(in) :: x(:,:)
    real(real64), intent(in) :: soft_targets(:,:)
    character(len=*), intent(in) :: names(:)
    type(ft_status_t), intent(out) :: st
    type(dd_fit_config_t), intent(in), optional :: cfg
    type(dd_head_t), intent(in), optional :: init_head
    character(len=*), intent(in), optional :: base_digest
    type(dd_fit_stats_t), intent(out), optional :: stats
    type(dd_fit_config_t) :: opt
    type(dd_fit_stats_t) :: loc_stats
    real(real64), allocatable :: features(:,:), norm_q(:,:), grad_w(:,:), grad_b(:)
    real(real64) :: loss, kl_div, gnorm
    integer :: d, n, k, i, j, m, step, rc
    logical :: warm, use_anchor

    head%ready = .false.
    head%version = 0
    head%base_digest = ""
    if (present(stats)) stats = dd_fit_stats_t()

    opt = dd_fit_config_t()
    if (present(cfg)) opt = cfg
    if (opt%steps < 1 .or. opt%steps > DD_MAX_STEPS) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "fit steps out of bounds [1, 2000]")
      return
    end if
    st = ft_status_err(FT_ERR_INVALID_ARG, "invalid fit hyperparameters")
    if (.not. ieee_is_finite(opt%lr) .or. .not. ieee_is_finite(opt%l2) .or. .not. ieee_is_finite(opt%anchor_l2)) return
    if (opt%lr <= 0.0_real64 .or. min(opt%l2, opt%anchor_l2) < 0.0_real64) return

    if (max(opt%lr, opt%l2, opt%anchor_l2) > fit_bound) then
      st = ft_status_err(FT_ERR_LIMIT, "fit hyperparameters outside numeric range")
      return
    end if

    call dd_validate_names(names, st)
    if (.not. ft_is_ok(st)) return

    st = ft_status_err(FT_ERR_LIMIT, "decision training size exceeds limits")
    if (size(x, 1, kind=int64) > int(DD_MAX_FEATURES, int64) .or. &
        size(x, 2, kind=int64) > int(DD_MAX_OBS, int64)) return
    d = size(x, 1)
    n = size(x, 2)
    k = size(names)
    if (d < 1 .or. n < 1) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "empty feature matrix")
      return
    end if
    if (int(d, int64) * int(n, int64) * int(k, int64) > DD_MAX_WORK) return

    if (size(soft_targets, 1, kind=int64) /= int(k, int64) .or. &
        size(soft_targets, 2, kind=int64) /= int(n, int64)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "soft-target shape does not match features/classes")
      return
    end if
    if (.not. all(ieee_is_finite(x))) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "non-finite feature value")
      return
    end if

    if (present(base_digest)) then
      if (len_trim(base_digest) > len(head%base_digest)) then
        st = ft_status_err(FT_ERR_INVALID_ARG, "base digest exceeds head storage")
        return
      end if
    end if

    warm = .false.
    if (present(init_head)) then
      if (.not. valid_parameters(init_head)) then
        st = ft_status_err(FT_ERR_INVALID_ARG, "invalid init_head parameters")
        return
      end if
      if (any(abs(init_head%weight) > fit_bound) .or. any(abs(init_head%bias) > fit_bound)) then
        st = ft_status_err(FT_ERR_LIMIT, "init_head outside training range")
        return
      end if
      if (init_head%version == huge(init_head%version)) then
        st = ft_status_err(FT_ERR_LIMIT, "head version exhausted")
        return
      end if
      if (size(init_head%center) /= d .or. size(init_head%names) /= k) then
        st = ft_status_err(FT_ERR_INVALID_ARG, "init_head dimensions mismatch")
        return
      end if
      do j = 1, k
        if (trim(init_head%names(j)) /= trim(names(j))) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "init_head class alignment mismatch")
          return
        end if
      end do
      if (present(base_digest)) then
        if (len_trim(init_head%base_digest) > 0 .and. &
            trim(init_head%base_digest) /= trim(base_digest)) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "init_head base digest mismatch")
          return
        end if
      end if
      warm = .true.
    end if

    call normalized_targets(soft_targets, norm_q, st)
    if (.not. ft_is_ok(st)) return
    allocate(head%center(d), head%weight(d, k), head%bias(k), head%names(k), &
             features(d, n), grad_w(d, k), grad_b(k), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate soft decision head")
      return
    end if

    do j = 1, k
      head%names(j) = trim(names(j))
    end do
    if (present(base_digest)) then
      head%base_digest = trim(base_digest)
    else if (warm) then
      head%base_digest = init_head%base_digest
    end if

    do i = 1, n
      do m = 1, d
        features(m, i) = real(x(m, i), real64)
      end do
    end do

    if (warm .and. opt%keep_center) then
      head%center = init_head%center
    else
      head%center = 0.0_real64
      do i = 1, n
        do m = 1, d
          head%center(m) = head%center(m) + features(m, i)
        end do
      end do
      head%center = head%center / real(n, real64)
    end if

    do i = 1, n
      do m = 1, d
        features(m, i) = features(m, i) - head%center(m)
      end do
      call normalize_vec(features(:, i))
    end do

    if (warm) then
      head%weight = init_head%weight
      head%bias = init_head%bias
      head%version = init_head%version + 1
    else
      head%weight = 0.0_real64
      head%bias = 0.0_real64
      head%version = 1
    end if

    use_anchor = warm .and. (opt%anchor_l2 > 0.0_real64)

    do step = 1, opt%steps
      if (use_anchor) then
        call dd_loss_and_grad(features, norm_q, head%weight, head%bias, opt%l2, &
                              loss, kl_div, grad_w, grad_b, &
                              init_head%weight, init_head%bias, opt%anchor_l2)
      else
        call dd_loss_and_grad(features, norm_q, head%weight, head%bias, opt%l2, &
                              loss, kl_div, grad_w, grad_b)
      end if
      if (step == 1) loc_stats%initial_loss = loss
      do j = 1, k
        head%bias(j) = head%bias(j) - opt%lr * grad_b(j)
        do m = 1, d
          head%weight(m, j) = head%weight(m, j) - opt%lr * grad_w(m, j)
        end do
      end do
      if (any(abs(head%weight) > fit_bound) .or. any(abs(head%bias) > fit_bound)) then
        head = dd_head_t()
        st = ft_status_err(FT_ERR_LIMIT, "update outside training range")
        return
      end if
    end do

    if (use_anchor) then
      call dd_loss_and_grad(features, norm_q, head%weight, head%bias, opt%l2, &
                            loss, kl_div, grad_w, grad_b, &
                            init_head%weight, init_head%bias, opt%anchor_l2)
    else
      call dd_loss_and_grad(features, norm_q, head%weight, head%bias, opt%l2, &
                            loss, kl_div, grad_w, grad_b)
    end if
    gnorm = 0.0_real64
    do j = 1, k
      gnorm = gnorm + grad_b(j) * grad_b(j)
      do m = 1, d
        gnorm = gnorm + grad_w(m, j) * grad_w(m, j)
      end do
    end do
    if (.not. ieee_is_finite(loc_stats%initial_loss) .or. .not. ieee_is_finite(loss) .or. &
        .not. ieee_is_finite(kl_div) .or. .not. ieee_is_finite(gnorm) .or. &
        .not. all(ieee_is_finite(head%weight)) .or. .not. all(ieee_is_finite(head%bias))) then
      head = dd_head_t()
      st = ft_status_err(FT_ERR_LIMIT, "non-finite fit result")
      return
    end if
    loc_stats%final_loss = loss
    loc_stats%final_kl = kl_div
    loc_stats%grad_norm = sqrt(gnorm)
    loc_stats%peak_bytes = 8_int64 * (int(d, int64) + 2_int64 * int(d, int64) * int(k, int64) + &
                                      2_int64 * int(k, int64) + int(d, int64) * int(n, int64) + &
                                      int(k, int64) * int(n, int64)) + 64_int64 * int(k, int64)

    head%ready = .true.
    loc_stats%head_digest = dd_head_digest(head)
    if (present(stats)) stats = loc_stats
    st = ft_status_ok()
  end subroutine dd_head_fit_soft

  !> Predict class probabilities and selective decision with abstention thresholds.
  subroutine dd_head_predict(head, x, result, st, min_prob, min_margin)
    type(dd_head_t), intent(in) :: head
    real(real32), intent(in) :: x(:)
    type(dd_result_t), intent(out) :: result
    type(ft_status_t), intent(out) :: st
    real(real64), intent(in), optional :: min_prob, min_margin
    real(real64) :: z(DD_MAX_CLASSES), log_p(DD_MAX_CLASSES), p(DD_MAX_CLASSES)
    real(real64) :: lim_prob, lim_margin, runner, dotv, hi, lo
    real(real64), allocatable :: v(:)
    integer :: d, k, i, j, rc
    logical :: invalid

    if (.not. valid_parameters(head)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "invalid prediction head")
      return
    end if
    d = size(head%center)
    if (size(x, kind=int64) /= int(d, int64)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "prediction feature size mismatch")
      return
    end if
    if (.not. all(ieee_is_finite(x))) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "non-finite prediction feature")
      return
    end if

    if (any(abs(head%weight) > fit_bound)) then
      st = ft_status_err(FT_ERR_LIMIT, "prediction weights outside training range")
      return
    end if
    lim_prob = 0.60_real64
    lim_margin = 0.15_real64
    if (present(min_prob)) lim_prob = min_prob
    if (present(min_margin)) lim_margin = min_margin
    invalid = .not. ieee_is_finite(lim_prob) .or. .not. ieee_is_finite(lim_margin)
    if (.not. invalid) invalid = min(lim_prob, lim_margin) < 0.0_real64 .or. max(lim_prob, lim_margin) > 1.0_real64
    if (invalid) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "thresholds must be finite probabilities")
      return
    end if

    k = size(head%names)
    allocate(v(d), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate prediction workspace")
      return
    end if

    do i = 1, d
      v(i) = real(x(i), real64) - head%center(i)
    end do
    call normalize_vec(v)

    do j = 1, k
      dotv = head%bias(j)
      do i = 1, d
        dotv = dotv + head%weight(i, j) * v(i)
      end do
      z(j) = dotv
    end do
    if (.not. all(ieee_is_finite(z(:k)))) then
      st = ft_status_err(FT_ERR_LIMIT, "non-finite prediction logits")
      return
    end if
    ! A finite maximum and minimum can still overflow when subtracted.
    ! The half span fits. Avoid halving very small values, which cannot
    ! cause span overflow in round-to-nearest arithmetic.
    hi = maxval(z(:k))
    lo = minval(z(:k))
    if (hi >= 2.0_real64*tiny(hi) .and. lo <= -2.0_real64*tiny(lo)) then
      if (0.5_real64*hi - 0.5_real64*lo > 0.5_real64*huge(hi)) then
        st = ft_status_err(FT_ERR_LIMIT, "prediction logit span outside numeric range")
        return
      end if
    end if
    call log_softmax_vec(z(:k), log_p(:k), p(:k))
    if (.not. all(ieee_is_finite(log_p(:k))) .or. .not. all(ieee_is_finite(p(:k)))) then
      st = ft_status_err(FT_ERR_LIMIT, "prediction outside numeric range")
      return
    end if
    result%n_classes = k
    result%probabilities(1:k) = p(1:k)
    result%menu_mass = 1.0_real64
    result%winner = maxloc(result%probabilities(1:k), dim=1)
    result%confidence = result%probabilities(result%winner)
    runner = 0.0_real64
    do j = 1, k
      if (j /= result%winner) runner = max(runner, result%probabilities(j))
    end do
    result%margin = result%confidence - runner

    if (result%margin <= 0.0_real64 .or. result%margin < lim_margin) then
      result%reason = "ambiguous"
    else if (result%confidence < lim_prob) then
      result%reason = "low-confidence"
    else
      result%selected = result%winner
      result%label = head%names(result%selected)
      result%reason = "selected"
    end if
    st = ft_status_ok()
  end subroutine dd_head_predict

  !> Capture a versioned in-memory snapshot bound to base and head digests.
  subroutine dd_snapshot_capture(head, snap, st)
    type(dd_head_t), intent(in) :: head
    type(dd_snapshot_t), intent(out) :: snap
    type(ft_status_t), intent(out) :: st

    if (.not. valid_parameters(head)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "cannot snapshot an invalid head")
      return
    end if
    snap%version = head%version
    snap%base_digest = head%base_digest
    snap%head_digest = dd_head_digest(head)
    snap%head = head
    snap%valid = .true.
    st = ft_status_ok()
  end subroutine dd_snapshot_capture

  !> Atomically roll back to a versioned snapshot after checking base and head digests.
  subroutine dd_snapshot_rollback(snap, expected_base_digest, head, st)
    type(dd_snapshot_t), intent(in) :: snap
    character(len=*), intent(in) :: expected_base_digest
    type(dd_head_t), intent(out) :: head
    type(ft_status_t), intent(out) :: st
    character(len=64) :: check_digest

    if (.not. snap%valid .or. .not. valid_parameters(snap%head)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "invalid decision head snapshot")
      return
    end if
    if (snap%version /= snap%head%version .or. snap%base_digest /= snap%head%base_digest) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "inconsistent decision snapshot metadata")
      return
    end if
    if (trim(snap%base_digest) /= trim(expected_base_digest)) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "snapshot base digest mismatch on rollback")
      return
    end if
    check_digest = dd_head_digest(snap%head)
    if (check_digest /= snap%head_digest) then
      st = ft_status_err(FT_ERR_INVALID_ARG, "snapshot head digest verification failed")
      return
    end if
    head = snap%head
    st = ft_status_ok()
  end subroutine dd_snapshot_rollback

end module dd_head
