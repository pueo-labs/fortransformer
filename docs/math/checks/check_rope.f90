! RoPE checks: (1) relative-position identity in real64; (2) float32 angle error of the iterative
! table used by ggml (theta = pos; theta *= theta_scale) against an exact real64 angle, including
! pair 0 exactness; (3) binary32 relative-position score drift at a fixed offset of 7.
program check_rope
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: nd = 64                       ! rotary width
  integer, parameter :: np = 6
  integer, parameter :: ndrift = 4
  integer :: pos(np) = [1, 100, 2047, 8191, 32767, 131071]
  integer :: drift_pos(ndrift) = [2047, 8191, 32767, 131071]
  real(real64), parameter :: base = 10000.0_real64
  real(real64) :: q(2), k(2), a, th, s1, s2, maxdiff, e_iter, e_direct, ce_iter, ce_direct, ang, e_pair0
  real(real32) :: theta, tscale, f(nd/2), t_direct
  real(real32) :: qh(nd), kh(nd), ref_score, cur_score, max_drift
  real(real32) :: cs_ref_q(nd/2), sn_ref_q(nd/2), cs_ref_k(nd/2), sn_ref_k(nd/2)
  real(real32) :: cs_p_q(nd/2), sn_p_q(nd/2), cs_p_k(nd/2), sn_p_k(nd/2)
  integer :: m, n, i, ip, p, trial
  ! (1) relative-position identity in real64
  maxdiff = 0
  do i = 1, 1000
    call random_number(q); call random_number(k); call random_number(a)
    m = int(a*5000); call random_number(a); n = int(a*5000); th = base**(-2.0_real64*3/nd)
    s1 = dot_rot(q, m*th, k, n*th)
    s2 = dot_rot(q, 0.0_real64, k, (n-m)*th)
    maxdiff = max(maxdiff, abs(s1-s2))
  end do
  print '(a,es9.2)', 'relative-position identity, max |difference| over 1000 random cases (real64): ', maxdiff
  ! (2) angle error
  tscale = real(base, real32) ** (-2.0_real32/real(nd, real32))
  do i = 1, nd/2; f(i) = real(base, real32) ** (-2.0_real32*real(i-1, real32)/real(nd, real32)); end do
  print '(a)', ' pos      pair-0 err      max |angle error| (iter)    (direct p*f)    max |cos,sin err| (iter)    (direct)'
  do ip = 1, np
    p = pos(ip); e_iter = 0; e_direct = 0; ce_iter = 0; ce_direct = 0; e_pair0 = 0
    theta = real(p, real32)
    do i = 1, nd/2
      ang = real(p, real64) * base**(-2.0_real64*(i-1)/nd)
      t_direct = real(p, real32) * f(i)
      if (i == 1) e_pair0 = abs(real(theta, real64) - ang)
      e_iter = max(e_iter, abs(real(theta,real64) - ang)); e_direct = max(e_direct, abs(real(t_direct,real64) - ang))
      ce_iter = max(ce_iter, abs(real(cos(theta),real64)-cos(ang)), abs(real(sin(theta),real64)-sin(ang)))
      ce_direct = max(ce_direct, abs(real(cos(t_direct),real64)-cos(ang)), abs(real(sin(t_direct),real64)-sin(ang)))
      theta = theta * tscale
    end do
    print '(i7,5(4x,es12.3))', p, e_pair0, e_iter, e_direct, ce_iter, ce_direct
  end do
  ! (3) binary32 relative-position drift for unit-norm q, k at fixed offset 7 vs base position 100
  call build_table_f32(100, tscale, cs_ref_q, sn_ref_q)
  call build_table_f32(107, tscale, cs_ref_k, sn_ref_k)
  print '(a)', 'binary32 iterative-table relative-position drift (offset=7 vs base pos 100, 500 unit-norm pairs):'
  do ip = 1, ndrift
    p = drift_pos(ip)
    call build_table_f32(p, tscale, cs_p_q, sn_p_q)
    call build_table_f32(p + 7, tscale, cs_p_k, sn_p_k)
    max_drift = 0.0_real32
    do trial = 1, 500
      call random_number(qh); call random_number(kh)
      qh = 2.0_real32 * qh - 1.0_real32
      kh = 2.0_real32 * kh - 1.0_real32
      qh = qh / sqrt(sum(qh * qh))
      kh = kh / sqrt(sum(kh * kh))
      ref_score = dot_rot_f32(qh, cs_ref_q, sn_ref_q, kh, cs_ref_k, sn_ref_k)
      cur_score = dot_rot_f32(qh, cs_p_q, sn_p_q, kh, cs_p_k, sn_p_k)
      max_drift = max(max_drift, abs(cur_score - ref_score))
    end do
    print '(a,i7,a,es11.3)', '  base pos=', p, '  max |score drift| = ', max_drift
  end do
contains
  pure subroutine build_table_f32(p_in, ts, cs, sn)
    integer, intent(in) :: p_in
    real(real32), intent(in) :: ts
    real(real32), intent(out) :: cs(:), sn(:)
    real(real32) :: th_loc
    integer :: idx
    th_loc = real(p_in, real32)
    do idx = 1, size(cs)
      cs(idx) = cos(th_loc)
      sn(idx) = sin(th_loc)
      th_loc = th_loc * ts
    end do
  end subroutine
  pure function dot_rot_f32(qv, cq, sq, kv, ck, sk) result(s)
    real(real32), intent(in) :: qv(:), cq(:), sq(:), kv(:), ck(:), sk(:)
    real(real32) :: s, qa, qb, ka, kb, rq1, rq2, rk1, rk2
    real(real64) :: acc
    integer :: idx
    acc = 0.0_real64
    do idx = 1, size(cq)
      qa = qv(2 * idx - 1); qb = qv(2 * idx)
      ka = kv(2 * idx - 1); kb = kv(2 * idx)
      rq1 = qa * cq(idx) - qb * sq(idx)
      rq2 = qa * sq(idx) + qb * cq(idx)
      rk1 = ka * ck(idx) - kb * sk(idx)
      rk2 = ka * sk(idx) + kb * ck(idx)
      acc = acc + real(rq1 * rk1, real64) + real(rq2 * rk2, real64)
    end do
    s = real(acc, real32)
  end function
  function dot_rot(q, aq, k, ak) result(s)
    real(real64), intent(in) :: q(2), k(2), aq, ak
    real(real64) :: s, qr(2), kr(2)
    qr = [q(1)*cos(aq)-q(2)*sin(aq), q(1)*sin(aq)+q(2)*cos(aq)]
    kr = [k(1)*cos(ak)-k(2)*sin(ak), k(1)*sin(ak)+k(2)*cos(ak)]
    s = qr(1)*kr(1) + qr(2)*kr(2)
  end function
end program
