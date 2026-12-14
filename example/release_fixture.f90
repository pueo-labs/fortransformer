! Generate a tiny local inference fixture for clean-host release checks.
program release_fixture
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  implicit none
  type(ft_status_t) :: st
  character(len=*), parameter :: path="release-smoke.gguf"
  logical :: exists
  inquire(file=path, exist=exists)
  if (exists) error stop "release-smoke.gguf already exists"
  call ft_gen_synthetic_llama_f32_gguf(path,1,32,4,2,64,64,.true.,.false.,st)
  if (.not. ft_is_ok(st)) error stop st%message
end program release_fixture
