program test_decision
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  use fortransformer, only: ft_decision_head_t,ft_decision_result_t,ft_decision_fit,ft_decision_predict, &
    ft_decision_tokens,ft_status_t,ft_is_ok,int32,real32,real64
  implicit none
  type(ft_decision_head_t) :: head
  type(ft_decision_result_t) :: out
  type(ft_status_t) :: st
  character(8),parameter :: names(*)=[character(8)::"left","right"]
  integer(int32),parameter :: ids(*)=[0,2]
  real(real32) :: x(2,4),bad(3),large
  real(real64) :: p,nan
  real(real32),allocatable :: oversized(:,:)
  integer :: i

  x=reshape([-1.,0.,-2.,0.,1.,0.,2.,0.],shape(x))
  call ft_decision_predict(head,x(:,1),out,st)
  if (ft_is_ok(st)) error stop "untrained head"
  call ft_decision_fit(head,x,[1,1,2,2],names,st)
  if (.not.ft_is_ok(st)) error stop st%message
  do i=1,4
    call ft_decision_predict(head,x(:,i),out,st)
    if (.not.ft_is_ok(st)) error stop st%message
    if (out%selected/=merge(1,2,i<=2).or.out%confidence<0.95_real64) error stop "training"
    if (out%label/=names(out%selected)) error stop "class identity"
    if (abs(sum(out%probabilities)-1)>1e-14_real64) error stop "normalization"
  end do
  call ft_decision_predict(head,[0.,0.],out,st,0.0_real64,0.0_real64)
  if (.not.ft_is_ok(st).or.out%selected/=0.or.len_trim(out%label)>0) error stop "centroid"
  call ft_decision_predict(head,[1.],out,st)
  if (ft_is_ok(st)) error stop "feature shape"
  call ft_decision_predict(head,[1.,ieee_value(0.,ieee_positive_inf)],out,st)
  if (ft_is_ok(st)) error stop "infinite input"
  call ft_decision_fit(head,x,[1,1,1,1],names,st)
  if (ft_is_ok(st)) error stop "missing class"
  call ft_decision_predict(head,x(:,1),out,st)
  if (ft_is_ok(st)) error stop "stale model after failed fit"
  call ft_decision_fit(head,x,[0,1,2,2],names,st)
  if (ft_is_ok(st)) error stop "bad target"
  call ft_decision_fit(head,x,[1,2],names,st)
  if (ft_is_ok(st)) error stop "target count"
  call ft_decision_fit(head,x,[1,1,2,2],["yes","yes"],st)
  if (ft_is_ok(st)) error stop "duplicate name"
  call ft_decision_fit(head,x,[1,1,2,2],["yes","   "],st)
  if (ft_is_ok(st)) error stop "empty name"
  call ft_decision_fit(head,x,[1,1,2,2],["a b","def"],st)
  if (ft_is_ok(st)) error stop "embedded blank"
  allocate(oversized(16385,2))
  call ft_decision_fit(head,oversized,[1,2],names,st)
  if (ft_is_ok(st)) error stop "size guard"
  x(2,1)=ieee_value(0.,ieee_quiet_nan)
  call ft_decision_fit(head,x,[1,1,2,2],names,st)
  if (ft_is_ok(st)) error stop "training NaN"
  large=huge(1.0_real32)
  x(2,:)=0
  x(1,:)=[large,large,-large,-large]
  call ft_decision_fit(head,x,[1,1,2,2],names,st)
  if (.not.ft_is_ok(st)) error stop st%message
  call ft_decision_predict(head,x(:,1),out,st)
  if (.not.ft_is_ok(st).or.out%selected/=1) error stop "wide feature"

  call ft_decision_tokens([1000.,999.,998.],ids,names,out,st)
  if (.not.ft_is_ok(st)) error stop st%message
  p=1/(1+exp(-2.0_real64))
  if (abs(out%confidence-p)>1e-14_real64.or.abs(out%margin-(2*p-1))>1e-14_real64) error stop "conditional probability"
  if (abs(out%menu_mass-(1+exp(-2.0_real64))/(1+exp(-1.0_real64)+exp(-2.0_real64)))>1e-14_real64) error stop "menu"
  call ft_decision_tokens([1000.,999.,998.],[2,0],names(2:1:-1),out,st)
  if (out%selected/=2.or.out%label/="left") error stop "permutation"
  call ft_decision_tokens([large,0.,-large],ids,names,out,st)
  if (.not.ft_is_ok(st).or.out%selected/=1) error stop "extreme logits"
  call ft_decision_tokens([-100.,1000.,-200.],ids,names,out,st)
  if (out%reason/="outside-menu".or.out%selected/=0.or.out%confidence<0.99_real64) error stop "outside mass"
  call ft_decision_tokens([2.,2.,0.],ids,names,out,st)
  if (out%reason/="outside-menu") error stop "outside tie"
  call ft_decision_tokens([2.,0.,2.],ids,names,out,st,0.0_real64,0.0_real64)
  if (out%reason/="ambiguous") error stop "menu tie"
  call ft_decision_tokens([2.,1.,0.],ids,names,out,st,min_mass=0.99_real64)
  if (out%reason/="low-mass") error stop "mass"
  call ft_decision_tokens([2.,1.,0.],ids,names,out,st,min_prob=0.99_real64)
  if (out%reason/="low-confidence") error stop "confidence"
  nan=ieee_value(0.0_real64,ieee_quiet_nan)
  call ft_decision_tokens([2.,1.,0.],ids,names,out,st,min_margin=nan)
  if (ft_is_ok(st).or.out%selected/=0) error stop "NaN threshold"
  call ft_decision_tokens([2.,1.,0.],ids,names,out,st,min_mass=-0.1_real64)
  if (ft_is_ok(st)) error stop "threshold range"
  bad=[2.,1.,ieee_value(0.,ieee_quiet_nan)]
  call ft_decision_tokens(bad,ids,names,out,st)
  if (ft_is_ok(st)) error stop "NaN logit"
  call ft_decision_tokens([2.,1.,0.],[1,1],names,out,st)
  if (ft_is_ok(st)) error stop "duplicate code"
  call ft_decision_tokens([2.,1.,0.],[-1,2],names,out,st)
  if (ft_is_ok(st)) error stop "negative code"
  call ft_decision_tokens([2.,1.,0.],[0,3],names,out,st)
  if (ft_is_ok(st)) error stop "code out of bounds"
  print '(a)', "test_decision: fitted heads, probability mass, abstention and input checks passed"
end program
