!> Command-line entry point. Hello-world level on purpose.
program main
  use fortransformer, only: banner
  implicit none

  print '(a)', banner()
  print '(a)', "> be me"
  print '(a)', "> 1957"
  print '(a)', "> still doing your matmuls"
end program main
