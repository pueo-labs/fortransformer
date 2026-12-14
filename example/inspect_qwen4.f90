! Verify one specific Qwen4 text layout without loading its weights.
program inspect_qwen4
  use ft_kinds, only: int8,int32,int64,real32
  use ft_status, only: ft_status_t,ft_is_ok
  use ft_bytes, only: ft_stream_t,ft_stream_open,ft_stream_close
  use ft_gguf, only: ft_gguf_info_t,ft_gguf_find_tensor
  use ft_qwen4_layout, only: ft_qwen4_inspect,ft_qwen4_ple_rows,ft_qwen4_gather
  use ft_sha256, only: ft_sha256_bytes
  implicit none
  type(ft_gguf_info_t) :: info
  type(ft_status_t) :: st
  type(ft_stream_t) :: stream
  integer(int32) :: ids(3)
  integer(int64) :: rows(16),table
  integer(int8) :: bytes(4096)
  real(real32) :: values(128,16)
  character(:),allocatable :: path
  character(12) :: arg
  character(64) :: digest
  integer :: n,i,rc,length

  n = command_argument_count()-1
  if (n < 0 .or. n > 3) error stop "usage: inspect_qwen4 MODEL.gguf [oldest_id ... current_id]"
  do i=1,n
    call get_command_argument(i+1,arg,status=rc)
    if (rc /= 0 .or. len_trim(arg) == 0 .or. verify(trim(arg),"0123456789") /= 0) error stop "invalid ID"
    read(arg,*,iostat=rc) ids(i)
    if (rc /= 0) error stop "invalid ID"
  end do
  if (n > 0) then
    call ft_qwen4_ple_rows(ids(:n),rows,st)
    if (.not. ft_is_ok(st)) error stop st%message
  end if
  call get_command_argument(1,length=length)
  allocate(character(length)::path)
  call get_command_argument(1,path)
  call ft_qwen4_inspect(path,info,st)
  if (.not. ft_is_ok(st)) error stop st%message
  table = ft_gguf_find_tensor(info,"per_layer_token_embd.weight")
  print '(a)', "Qwen4-35B-A3B BF16 text layout matched. Inference unavailable."
  print '(a,i0,a,i0)', "tensors=",info%tensor_count," bytes=",info%total_tensor_bytes
  print '(a,i0,a,i0)', "ple_offset=",info%tensors(table)%abs_offset," ple_bytes=",info%tensors(table)%n_bytes
  if (n > 0) then
    call ft_stream_open(stream,path,st)
    if (.not. ft_is_ok(st)) error stop st%message
    call ft_qwen4_gather(info,stream,table,rows,values,bytes,st)
    call ft_stream_close(stream)
    if (.not. ft_is_ok(st)) error stop st%message
    call ft_sha256_bytes(bytes,digest)
    print '(a,16(1x,i0))', "rows",rows
    print '(a,a)', "ple_sha256=",digest
  end if
end program
