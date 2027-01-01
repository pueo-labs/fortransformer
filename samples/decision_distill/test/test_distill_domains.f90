! Offline binary64 regressions for decision distillation.
program test_distill_domains
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, &
                                           ieee_negative_inf, ieee_is_finite
  use, intrinsic :: ieee_exceptions, only: ieee_overflow, ieee_get_flag, ieee_set_flag, ieee_underflow
  use fortransformer, only: real32, real64, ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG, FT_ERR_LIMIT
  use dd_head, only: dd_head_t, dd_result_t, dd_fit_config_t, dd_fit_stats_t, DD_PROB_SUM_TOL, &
                     dd_loss_and_grad, dd_head_fit_soft, dd_head_predict
  implicit none
  real(real64), parameter :: shift = 2.0_real64**54, tol = 32 * epsilon(1.0_real64)
  real(real32), parameter :: x(1,1) = 0.0_real32
  character(1), parameter :: names(2) = ['a','b']
  type(dd_fit_config_t), parameter :: one = dd_fit_config_t(steps=1)
  type(dd_head_t) :: seed
  type(ft_status_t) :: st
  real(real64) :: q(2,1), upper, lower

  q = 0.5_real64
  call dd_head_fit_soft(seed, x, q, names, st, one)
  if (.not. ft_is_ok(st)) error stop "seed fit"
  call translated(0.0_real64)
  call translated(shift)
  call translated(-shift)
  call probability_grid()
  call geometric_grid()
  call rare_target()
  upper = 1.0_real64 + DD_PROB_SUM_TOL
  lower = 1.0_real64 - DD_PROB_SUM_TOL
  call mass_boundary(nearest(upper, -1.0_real64), .true.)
  call mass_boundary(nearest(upper,  1.0_real64), .false.)
  call mass_boundary(nearest(lower,  1.0_real64), .true.)
  call mass_boundary(nearest(lower, -1.0_real64), .false.)
  call invalid_number(ieee_value(0.0_real64, ieee_quiet_nan))
  call invalid_number(ieee_value(0.0_real64, ieee_positive_inf))
  call invalid_number(ieee_value(0.0_real64, ieee_negative_inf))
  call invalid_state()
  call snapshot_controls()
  call normalized_check()
  call prediction_span()
  call overflow_control()
  print '(a)', "test_distill_domains passed"
contains
  subroutine translated(offset)
    real(real64), intent(in) :: offset
    type(dd_head_t) :: h
    type(dd_result_t) :: r
    real(real64) :: f(1,1), target(2,1), loss, kl, gw(1,2), gb(2), expected
    h = seed
    h%bias = offset
    f = 1.0_real64
    target(:,1) = [1.0_real64, -0.0_real64]
    call dd_loss_and_grad(f,target,h%weight,h%bias,0.0_real64,loss,kl,gw,gb)
    if (.not. ieee_is_finite(loss) .or. .not. ieee_is_finite(kl) .or. &
        .not. all(ieee_is_finite(gw)) .or. .not. all(ieee_is_finite(gb))) error stop "nonfinite tie"
    if (abs(loss-log(2.0_real64)) > tol .or. abs(kl-loss) > tol) error stop "translated tie loss"
    if (maxval(abs(gb-[-0.5_real64,0.5_real64])) > tol .or. &
        maxval(abs(gw(1,:)-gb)) > tol) error stop "translated tie gradient"
    h%bias(2) = offset - 4.0_real64
    expected = 1.0_real64 / (1.0_real64 + exp(-4.0_real64))
    call dd_head_predict(h,x(:,1),r,st,min_prob=0.99_real64)
    if (.not. ft_is_ok(st) .or. r%winner /= 1 .or. r%selected /= 0 .or. &
        r%reason /= "low-confidence") error stop "false high confidence"
    if (.not. all(ieee_is_finite(r%probabilities))) error stop "nonfinite prediction"
    if (abs(r%probabilities(1)-expected) > tol .or. &
        abs(r%probabilities(2)-(1.0_real64-expected)) > tol) error stop "gap probabilities"
    h%bias(1) = offset - 4.0_real64
    h%bias(2) = offset
    call dd_head_predict(h,x(:,1),r,st,min_prob=0.98_real64)
    if (.not. ft_is_ok(st) .or. r%selected /= 2 .or. r%label /= "b") error stop "reversed gap"
  end subroutine translated

  ! 7 class counts, 13 offsets, one tie and 8 gaps in both orders.
  subroutine probability_grid()
    integer, parameter :: counts(*) = [2,3,4,7,16,31,64], gaps(*) = [0,4,8,16,32,64,128,512,1024]
    real(real64), parameter :: offsets(*) = [0.0_real64,4.0_real64,-4.0_real64,1024.0_real64,-1024.0_real64, &
        2.0_real64**24,-2.0_real64**24,2.0_real64**40,-2.0_real64**40,2.0_real64**50,-2.0_real64**50,shift,-shift]
    type(dd_head_t), allocatable :: h
    type(dd_result_t) :: r
    real(real64) :: mass, expected, target(64,1)
    character(2) :: classes(64)
    integer :: i, j, c, k, first, g, checked
    allocate(h)
    do i = 1, 64
      write(classes(i),'(i0)') i
    end do
    checked = 0
    do c = 1, size(counts)
      k = counts(c)
      target(:k,1) = 1.0_real64 / real(k,real64)
      call dd_head_fit_soft(h,x,target(:k,:),classes(:k),st,one)
      if (.not. ft_is_ok(st)) error stop "grid fit"
      if (.not. allocated(h%bias)) error stop "missing grid bias"
      if (size(h%bias) /= k) error stop "grid bias size"
      do g = 1, size(gaps)
        expected = 1.0_real64 / (1.0_real64 + real(k-1,real64) * exp(-real(gaps(g),real64)))
        do first = 1, k, k-1
          if (gaps(g) == 0 .and. first /= 1) cycle
          do j = 1, size(offsets)
            h%bias(:k) = offsets(j) - real(gaps(g),real64)
            h%bias(first) = offsets(j)
            call dd_head_predict(h,x(:,1),r,st,min_prob=0.99_real64)
            if (.not. ft_is_ok(st) .or. r%n_classes /= k .or. r%winner /= first) error stop "grid winner"
            if (.not. all(ieee_is_finite(r%probabilities))) error stop "grid nonfinite"
            mass = 0.0_real64
            do i = 1, k
              mass = mass + r%probabilities(i)
            end do
            if (abs(mass-1.0_real64) > tol) error stop "grid mass"
            if (abs(r%probabilities(first)-expected) > 8*epsilon(1.0_real64)) error stop "grid confidence"
            if (r%selected /= merge(first,0,expected >= 0.99_real64)) error stop "grid decision"
            checked = checked + 1
          end do
        end do
      end do
    end do
    if (checked /= 1547) error stop "grid incomplete"
  end subroutine probability_grid

  ! Five distinct logits form a geometric series. The target's mean rank
  ! is 51/16, so cross entropy is log(Z) + gap * 51/16 independently
  ! of the implementation's log-softmax and accumulation order.
  subroutine geometric_grid()
    real(real64), parameter :: offsets(*) = [0.0_real64, 17.0_real64, -17.0_real64, &
      2.0_real64**31, -2.0_real64**31, 2.0_real64**48, -2.0_real64**48, 2.0_real64**52, -2.0_real64**52]
    integer, parameter :: gaps(*) = [1,2,3,5,7,9,15,33,61,173,177,178,180,185,186,187,255,257]
    character(1), parameter :: labels(5) = ['a','b','c','d','e']
    real(real64), parameter :: truth(5) = [0,1,3,4,8] / 16.0_real64
    type(dd_head_t), allocatable :: h
    type(dd_result_t) :: r
    real(real64) :: f(1,1), y(5,1), gw(1,5), gb(5), loss, kl, ratio, den, p(5), entropy, ce
    integer :: g, i, j, k, rotation, checked
    allocate(h)
    f = -1.0_real64
    y = 0.2_real64
    call dd_head_fit_soft(h,x,y,labels,st,one)
    if (.not. ft_is_ok(st)) error stop "five class setup"
    entropy = 0.0_real64
    do j = 2, 5
      entropy = entropy - truth(j)*log(truth(j))
    end do
    checked = 0
    do g = 1, size(gaps)
      ratio = exp(-real(gaps(g),real64))
      den = (1.0_real64-ratio**5)/(1.0_real64-ratio)
      ce = log(den) + (51.0_real64/16.0_real64)*real(gaps(g),real64)
      do i = 1, size(offsets)
        do rotation = 0, 4
          do j = 1, 5
            k = 1 + mod(j-1+rotation,5)
            h%bias(k) = offsets(i) - real((j-1)*gaps(g),real64)
            p(k) = ratio**(j-1)/den
            y(k,1) = truth(j)
          end do
          call dd_head_predict(h,x(:,1),r,st,min_prob=0.90_real64)
          if (.not. ft_is_ok(st) .or. r%winner /= rotation+1) error stop "geometric winner"
          if (r%selected /= merge(rotation+1,0,1.0_real64/den >= 0.90_real64)) error stop "geometric decision"
          call dd_loss_and_grad(f,y,h%weight,h%bias,0.0_real64,loss,kl,gw,gb)
          if (.not. ieee_is_finite(loss) .or. .not. ieee_is_finite(kl) .or. .not. all(ieee_is_finite(gw)) .or. &
              .not. all(ieee_is_finite(gb)) .or. .not. all(ieee_is_finite(r%probabilities(:5)))) error stop "geometric nonfinite"
          if (maxval(abs(r%probabilities(:5)-p)) > tol) error stop "geometric probability"
          if (maxval(abs(gb-(p-y(:,1)))) > tol .or. maxval(abs(gw(1,:)+gb)) > tol) error stop "geometric gradient"
          if (abs(loss-ce) > tol*ce .or. abs(kl-(ce-entropy)) > tol*max(1.0_real64,ce-entropy)) error stop "geometric loss"
          checked = checked + 1
        end do
      end do
    end do
    if (checked /= 810) error stop "geometric grid incomplete"
  end subroutine geometric_grid

  subroutine rare_target()
    real(real64), parameter :: t = tiny(1.0_real64)
    real(real64) :: f(1,1), target(2,1), loss, kl, gw(1,2), gb(2)
    f = 0.0_real64
    target(:,1) = [1.0_real64, t]
    ! exp(-1024) rounds to zero. The positive target must still contribute.
    call dd_loss_and_grad(f,target,seed%weight,[shift,shift-1024.0_real64],0.0_real64,loss,kl,gw,gb)
    if (.not. ieee_is_finite(loss) .or. .not. ieee_is_finite(kl) .or. &
        .not. all(ieee_is_finite(gw)) .or. .not. all(ieee_is_finite(gb))) error stop "rare target nonfinite"
    if (abs(loss/t-1024.0_real64) > tol*1024 .or. abs(kl/t-(1024.0_real64+log(t))) > tol*1024 .or. &
        abs(gb(2)/t+1.0_real64) > tol) error stop "rare target log domain"
  end subroutine rare_target

  subroutine mass_boundary(mass, accept)
    real(real64), intent(in) :: mass
    logical, intent(in) :: accept
    type(dd_head_t) :: h
    real(real64) :: y(2,1)
    y(1,1) = 0.5_real64
    y(2,1) = mass - 0.5_real64
    call dd_head_fit_soft(h,x,y,names,st,one)
    if (accept) then
      if (.not. ft_is_ok(st) .or. .not. h%ready) error stop "inside mass rejected"
      if (.not. all(ieee_is_finite(h%bias))) error stop "nonfinite bias"
      if (maxval(abs(h%bias-(y(:,1)/mass-0.5_real64))) > tol) error stop "missing renormalization"
    else
      if (st%code /= FT_ERR_INVALID_ARG .or. h%ready) error stop "outside mass accepted"
    end if
  end subroutine mass_boundary

  subroutine reject_parameters(h)
    type(dd_head_t), intent(in) :: h
    type(dd_head_t) :: out
    type(dd_result_t) :: r
    call dd_head_predict(h,x(:,1),r,st)
    if (st%code /= FT_ERR_INVALID_ARG .or. r%winner /= 0 .or. r%selected /= 0 .or. &
        r%reason /= "unscored") error stop "invalid head scored"
    call dd_head_fit_soft(out,x,q,names,st,one,init_head=h)
    if (st%code /= FT_ERR_INVALID_ARG .or. out%ready) error stop "invalid warm start"
  end subroutine reject_parameters

  subroutine invalid_number(bad)
    real(real64), intent(in) :: bad
    type(dd_head_t) :: h
    type(dd_result_t) :: r
    type(dd_fit_config_t) :: cfg
    real(real64) :: bad_q(2,1)
    bad_q(1,1) = 0.5_real64
    bad_q(2,1) = bad
    call dd_head_fit_soft(h,x,bad_q,names,st,one)
    if (st%code /= FT_ERR_INVALID_ARG .or. h%ready) error stop "bad target"
    h = seed
    h%bias(2) = bad
    call reject_parameters(h)
    h = seed
    h%weight(1,1) = bad
    call reject_parameters(h)
    h = seed
    h%center(1) = bad
    call reject_parameters(h)
    call dd_head_predict(seed,x(:,1),r,st,min_margin=bad)
    if (st%code /= FT_ERR_INVALID_ARG .or. r%selected /= 0) error stop "bad margin"
    cfg = one
    cfg%anchor_l2 = bad
    call dd_head_fit_soft(h,x,q,names,st,cfg,init_head=seed)
    if (st%code /= FT_ERR_INVALID_ARG .or. h%ready) error stop "bad anchor penalty"
  end subroutine invalid_number

  subroutine invalid_state()
    type(dd_head_t) :: h, out
    h%ready = .true.
    call reject_parameters(h)
    h = seed
    deallocate(h%weight)
    allocate(h%weight(1,1))
    h%weight = 0.0_real64
    call reject_parameters(h)
    h = seed
    deallocate(h%bias)
    allocate(h%bias(0:1))
    h%bias = 0.0_real64
    call reject_parameters(h)
    h = seed
    h%version = 0
    call dd_head_fit_soft(out,x,q,names,st,one,init_head=h)
    if (st%code /= FT_ERR_INVALID_ARG .or. out%ready) error stop "invalid warm version"
    h%version = huge(h%version)
    call dd_head_fit_soft(out,x,q,names,st,one,init_head=h)
    if (st%code /= FT_ERR_LIMIT .or. out%ready) error stop "version rollover"
  end subroutine invalid_state

  subroutine snapshot_controls()
    use dd_head, only: dd_snapshot_t, dd_snapshot_capture, dd_snapshot_rollback, dd_head_digest
    type(dd_head_t) :: h, out
    type(dd_snapshot_t) :: snapshot
    call dd_head_fit_soft(h,x,q,names,st,one,base_digest=repeat('a',65))
    if (st%code /= FT_ERR_INVALID_ARG .or. h%ready) error stop "truncated base digest"
    h = seed
    deallocate(h%bias)
    if (len_trim(dd_head_digest(h)) /= 0) error stop "digested incomplete head"
    call dd_snapshot_capture(h,snapshot,st)
    if (st%code /= FT_ERR_INVALID_ARG .or. snapshot%valid) error stop "captured incomplete head"
    call dd_snapshot_capture(seed,snapshot,st)
    if (.not. ft_is_ok(st)) error stop "capture seed"
    snapshot%version = snapshot%version + 1
    call dd_snapshot_rollback(snapshot,seed%base_digest,out,st)
    if (st%code /= FT_ERR_INVALID_ARG .or. out%ready) error stop "inconsistent snapshot version"
    snapshot%version = seed%version
    snapshot%base_digest = "different"
    call dd_snapshot_rollback(snapshot,"different",out,st)
    if (st%code /= FT_ERR_INVALID_ARG .or. out%ready) error stop "inconsistent snapshot base"
    snapshot%base_digest = seed%base_digest
    deallocate(snapshot%head%center)
    call dd_snapshot_rollback(snapshot,seed%base_digest,out,st)
    if (st%code /= FT_ERR_INVALID_ARG .or. out%ready) error stop "incomplete snapshot"
  end subroutine snapshot_controls

  subroutine prediction_span()
    real(real64), parameter :: top = huge(1.0_real64), half = 0.5_real64 * top
    type(dd_head_t) :: h
    type(dd_result_t) :: r
    logical :: raised, prior
    integer :: j
    h = seed
    ! Halving a subnormal solely to test its span must not raise underflow.
    h%bias = nearest(0.0_real64,1.0_real64)
    call ieee_get_flag(ieee_underflow,prior)
    call ieee_set_flag(ieee_underflow,.false.)
    call dd_head_predict(h,x(:,1),r,st)
    call ieee_get_flag(ieee_underflow,raised)
    call ieee_set_flag(ieee_underflow,prior)
    if (.not. ft_is_ok(st) .or. r%reason /= "ambiguous" .or. raised) error stop "tiny tie underflow"
    call ieee_get_flag(ieee_overflow,prior)
    call ieee_set_flag(ieee_overflow,.false.)
    do j = 1, 2
      h%bias(j) = half
      h%bias(3-j) = -half
      call dd_head_predict(h,x(:,1),r,st)
      if (.not. ft_is_ok(st) .or. r%selected /= j) error stop "finite logit span rejected"
      h%bias(j) = nearest(half,1.0_real64)
      call dd_head_predict(h,x(:,1),r,st)
      if (st%code /= FT_ERR_LIMIT .or. r%winner /= 0) error stop "boundary overflow scored"
      h%bias(j) = top
      h%bias(3-j) = -top
      call dd_head_predict(h,x(:,1),r,st)
      if (st%code /= FT_ERR_LIMIT .or. r%selected /= 0 .or. &
          r%reason /= "unscored") error stop "extreme overflow scored"
    end do
    call ieee_get_flag(ieee_overflow,raised)
    call ieee_set_flag(ieee_overflow,prior)
    if (raised) error stop "overflow during prediction"
  end subroutine prediction_span

  subroutine normalized_check()
    use dd_head, only: dd_grad_check_t, dd_check_gradients
    type(dd_grad_check_t) :: report
    real(real64) :: f(1,1), y(2,1)
    integer :: signum
    f = 1.0_real64
    do signum = -1, 1, 2
      ! The raw mass would shift each analytic derivative by 2^-21 at this tie.
      y(1,1) = 0.5_real64
      y(2,1) = 0.5_real64 + signum * 2.0_real64**(-20)
      call dd_check_gradients(f,y,seed%weight,seed%bias,0.0_real64,1.0e-6_real64,report,st)
      if (.not. ft_is_ok(st) .or. .not. report%passed .or. report%n_checked /= 4) &
        error stop "gradient check must normalize like fit"
      y(2,1) = 0.5_real64 + signum * 2.0_real64**(-19)
      call dd_check_gradients(f,y,seed%weight,seed%bias,0.0_real64,1.0e-6_real64,report,st)
      if (st%code /= FT_ERR_INVALID_ARG .or. report%n_checked /= 0) error stop "invalid gradient mass"
    end do
  end subroutine normalized_check

  subroutine overflow_control()
    type(dd_head_t) :: h, out
    type(dd_fit_stats_t) :: stats
    type(dd_result_t) :: r
    type(dd_fit_config_t) :: cfg
    logical :: raised, prior
    h = seed
    h%weight(1,1) = 2.0_real64**530
    ! Refuse the warm start before squaring its weight, even with overflow traps.
    call ieee_get_flag(ieee_overflow,prior)
    call ieee_set_flag(ieee_overflow,.false.)
    call dd_head_fit_soft(out,x,q,names,st,one,init_head=h,stats=stats)
    if (st%code /= FT_ERR_LIMIT .or. out%ready .or. allocated(out%weight) .or. &
        len_trim(stats%head_digest) /= 0) error stop "overflow published"
    call dd_head_predict(h,x(:,1),r,st)
    if (st%code /= FT_ERR_LIMIT .or. r%selected /= 0) error stop "unsafe prediction weight"
    cfg = one
    cfg%lr = huge(1.0_real64)
    call dd_head_fit_soft(out,x,q,names,st,cfg)
    if (st%code /= FT_ERR_LIMIT .or. out%ready) error stop "unsafe learning rate"
    cfg%lr = 1.0e60_real64
    cfg%l2 = 1.0e60_real64
    h = seed
    h%weight(1,1) = 1.0_real64
    call dd_head_fit_soft(out,x,q,names,st,cfg,init_head=h)
    if (st%code /= FT_ERR_LIMIT .or. out%ready .or. allocated(out%weight)) error stop "unsafe update"
    call ieee_get_flag(ieee_overflow,raised)
    call ieee_set_flag(ieee_overflow,prior)
    if (raised) error stop "fit overflowed before rejection"
  end subroutine overflow_control
end program test_distill_domains
