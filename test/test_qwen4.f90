program test_qwen4
  use ft_gguf, only: ft_gguf_info_t,ft_gguf_kv_t,ft_gguf_find_kv,ft_gguf_find_tensor,GGML_TYPE_BF16
  use ft_kinds, only: int8,int32,int64,real32,real64
  use ft_status, only: ft_status_t,ft_is_ok
  use ft_qwen4_layout
  use ft_bytes, only: ft_stream_t,ft_stream_open,ft_stream_close,ft_encode_i64,ft_encode_u32,ft_encode_u16
  implicit none
  type(ft_status_t) :: st
  type(ft_gguf_info_t) :: info
  type(ft_stream_t) :: stream
  character(*),parameter :: path="ft_tmp_qwen4_layout.bin"
  integer(int8) :: bytes(4096),raw(4096)
  integer(int64) :: rows(16),prev(16),j
  integer :: n,u,i,layer
  real(real32) :: values(128,16)
  character(2) :: digits
  character(:),allocatable :: prefix

  call ft_qwen4_ple_rows([1,2,3],rows,st)
  if (.not.ft_is_ok(st)) error stop "valid window"
  if (any(rows /= [1764879,10601432,26138404,37791997,49446328,57408059,68871835,78489922, &
       86709308,91127701,104383366,118802336,121360669,132058981,142294433,158812204])) error stop "row indices"
  call ft_qwen4_ple_rows([248319],rows,st)
  if (.not.ft_is_ok(st) .or. rows(16)/=155497583) error stop "largest token"
  call ft_qwen4_ple_rows([1234],prev,st)
  call ft_qwen4_ple_rows([543,248044,1234],rows,st)
  if (any(rows/=prev)) error stop "predecessor cut"
  call ft_qwen4_ple_rows([1,2,248044],rows,st)
  if (rows(16)/=150593420) error stop "current EOS keeps history"
  call ft_qwen4_ple_rows([248320],rows,st)
  if (ft_is_ok(st)) error stop "invalid token"
  call ft_qwen4_ple_rows([-1],rows,st)
  if (ft_is_ok(st)) error stop "negative token"
  call ft_qwen4_ple_rows([1,2,3,4],rows,st)
  if (ft_is_ok(st)) error stop "unbounded history"
  call ft_qwen4_ple_rows([integer(int32)::],rows,st)
  if (ft_is_ok(st)) error stop "missing current token"

  ! A directory only. Never allocate the large tensors or create a sparse model.
  allocate(info%tensors(882))
  info%tensor_count=882
  n=0
    call add("per_layer_token_embd.weight",30,40960917504_int64,[128,160003584])
    call add("output.weight",30,1017118720_int64,[2048,248320])
    call add("token_embd.weight",30,1017118720_int64,[2048,248320])
    call add("output_hc_norm.weight",0,32768_int64,[8192])
    call add("output_hc_down.weight",30,4194304_int64,[8192,256])
    call add("output_hc_up.weight",30,4194304_int64,[256,8192])
  do layer=0,39
    write(digits,'(i0)') layer
    prefix="blk."//trim(digits)//"."

      call add(prefix//"hc_attn_norm.weight",0,32768_int64,[8192])
      call add(prefix//"ffn_gate_exps.weight",30,536870912_int64,[2048,512,256])
      call add(prefix//"ffn_up_exps.weight",30,536870912_int64,[2048,512,256])
      call add(prefix//"ffn_down_exps.weight",30,536870912_int64,[512,2048,256])
      call add(prefix//"hc_ffn_norm.weight",0,32768_int64,[8192])
      call add(prefix//"hc_ffn_up.weight",30,4194304_int64,[256,8192])
      call add(prefix//"ffn_down_shexp.weight",30,2097152_int64,[512,2048])
      call add(prefix//"ffn_gate_shexp.weight",30,2097152_int64,[2048,512])
      call add(prefix//"ffn_up_shexp.weight",30,2097152_int64,[2048,512])
      call add(prefix//"ffn_gate_inp_shexp.weight",0,8192_int64,[2048,1])
      call add(prefix//"hc_attn_down_inject.weight",30,4259840_int64,[8192,260])
      call add(prefix//"hc_attn_up.weight",30,4194304_int64,[256,8192])
      call add(prefix//"ffn_gate_inp.weight",0,2097152_int64,[2048,256])
      call add(prefix//"hc_ffn_down_inject.weight",30,4259840_int64,[8192,260])
    if (mod(layer,4)==3) then
        call add(prefix//"indexer.q_proj.weight",30,2097152_int64,[2048,512])
        call add(prefix//"indexer.k_proj.weight",30,524288_int64,[2048,128])
        call add(prefix//"attn_k.weight",30,2097152_int64,[2048,512])
        call add(prefix//"attn_q.weight",30,33554432_int64,[2048,8192])
        call add(prefix//"attn_v.weight",30,2097152_int64,[2048,512])
        call add(prefix//"indexer.k_norm.weight",0,512_int64,[128])
        call add(prefix//"indexer.q_norm.weight",0,512_int64,[128])
        call add(prefix//"attn_k_norm.weight",0,1024_int64,[256])
        call add(prefix//"attn_output.weight",30,16777216_int64,[4096,2048])
        call add(prefix//"attn_q_norm.weight",0,1024_int64,[256])
    else
        call add(prefix//"ssm_conv1d.weight",0,131072_int64,[4,8192])
        call add(prefix//"ssm_beta_alpha.weight",30,262144_int64,[2048,64])
        call add(prefix//"ssm_a",0,128_int64,[32])
        call add(prefix//"ssm_dt.bias",0,128_int64,[32])
        call add(prefix//"attn_qkv_gate.weight",30,50331648_int64,[2048,12288])
        call add(prefix//"ssm_norm.weight",0,512_int64,[128])
        call add(prefix//"ssm_out.weight",30,16777216_int64,[4096,2048])
    end if
    if (layer==1) then
      call add(prefix//"ple_key.weight",30,33554432_int64,[2048,8192])
      call add(prefix//"ple_norm_query.weight",0,32768_int64,[8192])
      call add(prefix//"ple_value.weight",30,8388608_int64,[2048,2048])
      call add(prefix//"ple_conv1d.weight",30,65536_int64,[4,8192])
      call add(prefix//"ple_norm_conv.weight",0,32768_int64,[8192])
      call add(prefix//"ple_norm_key.weight",0,32768_int64,[8192])
    end if
  end do
  if (n/=882) error stop "fixture count"
  call ft_qwen4_check_tensors(info,st)
  if (.not.ft_is_ok(st)) error stop st%message
  j=ft_gguf_find_tensor(info,"blk.39.ffn_down_exps.weight")
  info%tensors(j)%dims(3)=255
  call ft_qwen4_check_tensors(info,st)
  if (ft_is_ok(st)) error stop "expert count"
  info%tensors(j)%dims(3)=256
  j=ft_gguf_find_tensor(info,"per_layer_token_embd.weight")
  info%tensors(j)%n_bytes=40960917503_int64
  call ft_qwen4_check_tensors(info,st)
  if (ft_is_ok(st)) error stop "short table"
  info%tensors(j)%n_bytes=40960917504_int64
  info%tensors(1)%name=info%tensors(1)%name//" "
  call ft_qwen4_check_tensors(info,st)
  if (ft_is_ok(st)) error stop "trailing space"
  info%tensor_count=883
  call ft_qwen4_check_tensors(info,st)
  if (ft_is_ok(st)) error stop "excess tensor"

  allocate(info%kvs(41))
  n=1
  info%kvs(1)=ft_gguf_kv_t(key="general.architecture",val_type=8,s_val="qwen4exp")
  call key("block_count",40)
  call key("context_length",1048576)
  call key("embedding_length",2048)
  call key("attention.head_count",16)
  call key("attention.head_count_kv",2)
  call key("expert_count",256)
  call key("expert_used_count",8)
  call key("attention.key_length",256)
  call key("attention.value_length",256)
  call key("expert_feed_forward_length",512)
  call key("expert_shared_feed_forward_length",512)
  call key("ssm.conv_kernel",4)
  call key("ssm.state_size",128)
  call key("ssm.group_count",16)
  call key("ssm.time_step_rank",32)
  call key("ssm.inner_size",4096)
  call key("full_attention_interval",4)
  call key("rope.dimension_count",64)
  call key("hyper_connection.count",4)
  call key("hyper_connection.low_rank",256)
  call key("attention.indexer.head_count",4)
  call key("attention.indexer.key_length",128)
  call key("attention.indexer.top_k",2048)
  call key("ple.ngram_size",3)
  call key("ple.heads_per_ngram",8)
  call key("ple.conv_kernel",4)
  call key("ple.eos_token_id",248044)
  call key("ple.image_token_id",248056)
  call key("embedding_length_per_layer_input",128)
  n=n+1
  info%kvs(n)=ft_gguf_kv_t(key="qwen4exp.rope.freq_base",val_type=6,f_val=1.0e7_real64)
  n=n+1
  info%kvs(n)=ft_gguf_kv_t(key="qwen4exp.attention.layer_norm_rms_epsilon",val_type=6,f_val=real(1.0e-6_real32,real64))
  n=n+1
  info%kvs(n)=ft_gguf_kv_t(key="tokenizer.ggml.tokens",val_type=9,arr_type=8,arr_len=248320_int64)
  n=n+1
  info%kvs(n)=ft_gguf_kv_t(key="tokenizer.ggml.token_type",val_type=9,arr_type=5,arr_len=248320_int64)
  raw=0
  info%header_end=0
  info%is_little_endian=.false.
  call array("attention.recurrent_layers",7,[(merge(0_int64,1_int64,mod(i,4)==0),i=1,40)])
  call array("attention.compress_ratios",4,[(merge(4_int64,0_int64,mod(i,4)==0),i=1,40)])
  call array("rope.dimension_sections",5,[11_int64,11_int64,10_int64,0_int64])
  call array("ple.layers",5,[1_int64])
  call array("ple.layer_multipliers",10,[23703573157769_int64,20109073645365_int64,8052911324071_int64])
  call array("ple.head_offsets",10,int([0,10000019,20000098,30000201,40000322,50000461,60000602,70000771, &
    80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747],int64))
  call array("ple.head_vocab_sizes",10,int([10000019,10000079,10000103,10000121,10000139,10000141,10000169, &
    10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339],int64))
  info%kv_count=n
  call prepare()
  call ft_qwen4_check_metadata(info,stream,st)
  if (.not.ft_is_ok(st)) error stop st%message
  info%header_end=info%header_end-1
  call ft_qwen4_check_metadata(info,stream,st)
  if (ft_is_ok(st)) error stop "short header"
  info%header_end=info%header_end+1
  j=ft_gguf_find_kv(info,"qwen4exp.attention.compress_ratios")
  info%kvs(j)%arr_len=huge(1_int64)
  call ft_qwen4_check_metadata(info,stream,st)
  if (ft_is_ok(st)) error stop "unbounded compression array"
  info%kvs(j)%arr_len=40
  call cleanup()
  raw(1)=0
  call prepare()
  call ft_qwen4_check_metadata(info,stream,st)
  if (ft_is_ok(st)) error stop "wrong recurrence mask"
  call cleanup()

  ! Two small big-endian rows test stride, conversion and short reads.
  info%tensor_count=1
  info%tensors(1)%ggml_type=GGML_TYPE_BF16
  info%tensors(1)%n_dims=2
  info%tensors(1)%dims(1:2)=[128,2]
  info%tensors(1)%abs_offset=0
  info%tensors(1)%n_bytes=512
  info%file_size=size(raw)
  info%path=path
  raw=0
  call ft_encode_u16(16256_int32,raw,257_int64,.false.)
  call prepare()
  rows=0
  rows(16)=1
  call ft_qwen4_gather(info,stream,1_int64,rows,values,bytes,st)
  if (.not.ft_is_ok(st)) error stop st%message
  if (abs(values(1,16)-1)>epsilon(1.0).or.any(bytes(3841:)/=raw(257:512))) error stop "wrong row"
  rows(1)=huge(1_int64)
  call ft_qwen4_gather(info,stream,1_int64,rows,values,bytes,st)
  if (ft_is_ok(st)) error stop "overflowing row"
  rows(1)=0
  info%file_size=511
  call ft_qwen4_gather(info,stream,1_int64,rows,values,bytes,st)
  if (ft_is_ok(st)) error stop "truncated embedding"
  call cleanup()
  info%file_size=size(raw)
  call ft_encode_u16(32640_int32,raw,257_int64,.false.)
  call prepare()
  call ft_qwen4_gather(info,stream,1_int64,rows,values,bytes,st)
  if (ft_is_ok(st)) error stop "infinite embedding"
  call cleanup()
  print '(a)', "test_qwen4: directory, window, metadata and range checks passed"
contains
  subroutine prepare()
    open(newunit=u,file=path,access="stream",form="unformatted",status="replace")
    write(u) raw
    close(u)
    call ft_stream_open(stream,path,st)
    if (.not.ft_is_ok(st)) error stop st%message
  end subroutine
  subroutine cleanup()
    call ft_stream_close(stream)
    open(newunit=u,file=path,status="old")
    close(u,status="delete")
  end subroutine
  subroutine key(s,x)
    character(*),intent(in) :: s
    integer,intent(in) :: x
    n=n+1
    info%kvs(n)=ft_gguf_kv_t(key="qwen4exp."//s,val_type=4,u_val=int(x,int64))
  end subroutine
  subroutine array(s,k,x)
    character(*),intent(in) :: s
    integer,intent(in) :: k
    integer(int64),intent(in) :: x(:)
    integer :: a
    n=n+1
    info%kvs(n)=ft_gguf_kv_t(key="qwen4exp."//s,val_type=9,arr_type=k,arr_len=size(x,kind=int64), &
                            arr_data_offset=info%header_end)
    do a=1,size(x)
      select case(k)
      case(7)
        raw(info%header_end+1)=int(x(a),int8)
        info%header_end=info%header_end+1
      case(10)
        call ft_encode_i64(x(a),raw,info%header_end+1,.false.)
        info%header_end=info%header_end+8
      case default
        call ft_encode_u32(x(a),raw,info%header_end+1,.false.)
        info%header_end=info%header_end+4
      end select
    end do
  end subroutine
  subroutine add(s,k,b,d)
    character(*),intent(in) :: s
    integer,intent(in) :: k,d(:)
    integer(int64),intent(in) :: b
    n=n+1
    associate(t=>info%tensors(n))
      t%name=s
      t%ggml_type=k
      t%n_dims=size(d)
      t%dims(:size(d))=d
      t%n_elements=product(int(d,int64))
      t%n_bytes=b
    end associate
  end subroutine
end program
