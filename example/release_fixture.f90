! Generate a tiny local inference fixture for clean-host release checks.
program release_fixture
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_qwen2_gguf
  implicit none
  type(ft_status_t) :: st
  character(32) :: option
  character(:), allocatable :: path
  integer :: rc
  logical :: exists
  option=""
  if (command_argument_count()>0) then
    call get_command_argument(1,option,status=rc)
    if (rc/=0.or.option/="--routing".or.command_argument_count()/=1) error stop "usage: release_fixture [--routing]"
  end if
  path="release-smoke.gguf"
  if (option=="--routing") path="routing-smoke.gguf"
  inquire(file=path, exist=exists)
  if (exists) error stop path//" already exists"
  if (option=="--routing") then
    call ft_gen_synthetic_qwen2_gguf(path,1,16,2,1,32,1024,.true.,st)
  else
    call ft_gen_synthetic_llama_f32_gguf(path,1,32,4,2,64,64,.true.,.false.,st)
  end if
  if (.not. ft_is_ok(st)) error stop st%message
end program release_fixture
