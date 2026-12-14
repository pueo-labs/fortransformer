program consumer
  use fortransformer, only: banner, ft_exp_portable, real32, ft_status_t, ft_is_ok, &
    ft_decision_head_t, ft_decision_result_t, ft_decision_fit, ft_decision_predict
  implicit none
  type(ft_decision_head_t) :: head
  type(ft_decision_result_t) :: result
  type(ft_status_t) :: st
  real(real32) :: x(2,4)
  x = reshape([-1.,0.,-2.,0.,1.,0.,2.,0.],shape(x))
  call ft_decision_fit(head,x,[1,1,2,2],[character(5)::"left","right"],st)
  if (.not.ft_is_ok(st)) error stop st%message
  call ft_decision_predict(head,[1.,0.],result,st)
  if (.not.ft_is_ok(st)) error stop st%message
  if (result%selected/=2.or.result%label/="right") error stop "decision"
  print '(a)', "installed decision head passed"
  if (abs(ft_exp_portable(0.0_real32)-1.0_real32)>1.e-6_real32) error stop "exp"
  print '(a)', banner()
end program consumer
