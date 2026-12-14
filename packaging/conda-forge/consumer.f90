program consumer
  use fortransformer, only: banner, ft_exp_portable, real32
  implicit none
  if (abs(ft_exp_portable(0.0_real32)-1.0_real32)>1.e-6_real32) error stop "exp"
  print '(a)', banner()
end program consumer
