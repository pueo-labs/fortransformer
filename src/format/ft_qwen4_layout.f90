! Structural preflight for the December Qwen4-35B-A3B BF16 text GGUF.
! This is a narrow profile, never a fallback for other Qwen architectures.
module ft_qwen4_layout
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_find_tensor, ft_gguf_find_kv, &
    ft_gguf_read_tensor_range_stream, GGML_TYPE_F32, GGML_TYPE_BF16, GGUF_TYPE_UINT32, GGUF_TYPE_INT32, &
    GGUF_TYPE_BOOL, GGUF_TYPE_UINT64, GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, GGUF_TYPE_FLOAT32
  use ft_bytes, only: ft_stream_t, ft_stream_open, ft_stream_close, ft_stream_seek, ft_stream_read_bytes, &
    ft_decode_u64_checked, ft_decode_u32, ft_decode_u16
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, FT_ERR_FORMAT, &
    FT_ERR_UNSUPPORTED, FT_ERR_INVALID_ARG
  use ft_f16, only: ft_bf16_bits_to_f32
  implicit none
  private
  public :: ft_qwen4_inspect, ft_qwen4_ple_rows, ft_qwen4_gather
  public :: ft_qwen4_check_tensors, ft_qwen4_check_metadata

  integer(int64), parameter :: multipliers(3) = [23703573157769_int64,20109073645365_int64,8052911324071_int64]
  integer(int64), parameter :: buckets(16) = [10000019,10000079,10000103,10000121,10000139,10000141,10000169, &
    10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
  integer(int64), parameter :: offsets(16) = [0,10000019,20000098,30000201,40000322,50000461,60000602, &
    70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
  integer, parameter :: vocab = 248320, ple_eos = 248044
contains

  subroutine ft_qwen4_inspect(path, info, st)
    character(*), intent(in) :: path
    type(ft_gguf_info_t), intent(out) :: info
    type(ft_status_t), intent(out) :: st
    type(ft_stream_t) :: stream

    ! Generic inspection checks duplicate names, alignment, overlaps and file extents.
    call ft_gguf_inspect(path, info, st)
    if (.not. ft_is_ok(st)) return
    if (info%has_split) then
      st = ft_status_err(FT_ERR_UNSUPPORTED, "expected a single Qwen4 BF16 file")
      return
    end if
    call ft_stream_open(stream,path,st)
    if (.not. ft_is_ok(st)) return
    if (stream%file_size /= info%file_size) then
      st = ft_status_err(FT_ERR_FORMAT, "GGUF size changed after inspection")
    else
      call ft_qwen4_check_metadata(info,stream,st)
    end if
    call ft_stream_close(stream)
    if (ft_is_ok(st)) call ft_qwen4_check_tensors(info,st)
  end subroutine

  ! Validate the model-specific fields of an already inspected GGUF.
  subroutine ft_qwen4_check_metadata(info, stream, st)
    type(ft_gguf_info_t), intent(in) :: info
    type(ft_stream_t), intent(inout) :: stream
    type(ft_status_t), intent(out) :: st
    character(*), parameter :: ns = "qwen4exp."
    integer(int64) :: idx, recur(40), compression(40)
    integer :: i

    st = ft_status_err(FT_ERR_FORMAT,"invalid GGUF metadata directory")
    if (.not. allocated(info%kvs)) return
    if (info%kv_count /= size(info%kvs,kind=int64)) return
    do i = 1,size(info%kvs)
      if (.not. allocated(info%kvs(i)%key)) return
      if (len_trim(info%kvs(i)%key) /= len(info%kvs(i)%key)) return
    end do
    st = ft_status_err(FT_ERR_UNSUPPORTED,"expected architecture qwen4exp")
    idx = ft_gguf_find_kv(info,"general.architecture")
    if (idx == 0) return
    if (info%kvs(idx)%val_type /= GGUF_TYPE_STRING .or. .not. allocated(info%kvs(idx)%s_val)) return
    if (info%kvs(idx)%s_val /= "qwen4exp" .or. len(info%kvs(idx)%s_val) /= 8) return
    st = ft_status_ok()
    call uint("block_count",40)
    call uint("embedding_length",2048)
    call uint("context_length",1048576)
    call uint("attention.head_count",16)
    call uint("attention.head_count_kv",2)
    call uint("attention.key_length",256)
    call uint("attention.value_length",256)
    call uint("attention.indexer.head_count",4)
    call uint("attention.indexer.key_length",128)
    call uint("attention.indexer.top_k",2048)
    call uint("full_attention_interval",4)
    call uint("expert_count",256)
    call uint("expert_used_count",8)
    call uint("expert_feed_forward_length",512)
    call uint("expert_shared_feed_forward_length",512)
    call uint("ssm.conv_kernel",4)
    call uint("ssm.state_size",128)
    call uint("ssm.group_count",16)
    call uint("ssm.time_step_rank",32)
    call uint("ssm.inner_size",4096)
    call uint("hyper_connection.count",4)
    call uint("hyper_connection.low_rank",256)
    call uint("rope.dimension_count",64)
    call scalar("rope.freq_base",10000000.0_real32)
    call scalar("attention.layer_norm_rms_epsilon",1.0e-6_real32)
    call uint("ple.ngram_size",3)
    call uint("ple.heads_per_ngram",8)
    call uint("ple.conv_kernel",4)
    call uint("ple.eos_token_id",ple_eos)
    call uint("ple.image_token_id",248056)
    call uint("embedding_length_per_layer_input",128)
    call array_header("tokenizer.ggml.tokens", GGUF_TYPE_STRING,vocab)
    call array_header("tokenizer.ggml.token_type", GGUF_TYPE_INT32,vocab)
    recur = 1
    recur(4::4) = 0
    compression = 4 * (1 - recur)
    call vector("attention.recurrent_layers", GGUF_TYPE_BOOL, recur)
    call vector("attention.compress_ratios", GGUF_TYPE_UINT32, compression)
    call vector("rope.dimension_sections", GGUF_TYPE_INT32, [11_int64,11_int64,10_int64,0_int64])
    call vector("ple.layers", GGUF_TYPE_INT32, [1_int64])
    call vector("ple.layer_multipliers", GGUF_TYPE_UINT64, multipliers)
    call vector("ple.head_offsets", GGUF_TYPE_UINT64, offsets)
    call vector("ple.head_vocab_sizes", GGUF_TYPE_UINT64, buckets)
  contains
    subroutine uint(key,expected)
      character(*),intent(in) :: key
      integer,intent(in) :: expected
      if (.not. ft_is_ok(st)) return
      idx = ft_gguf_find_kv(info,ns//key)
      if (idx > 0) then
        if (info%kvs(idx)%val_type == GGUF_TYPE_UINT32 .and. info%kvs(idx)%u_val == expected) return
      end if
      st = ft_status_err(FT_ERR_FORMAT,"unexpected or missing "//ns//key)
    end subroutine

    subroutine scalar(key,expected)
      character(*),intent(in) :: key
      real(real32),intent(in) :: expected
      if (.not. ft_is_ok(st)) return
      idx = ft_gguf_find_kv(info,ns//key)
      if (idx > 0) then
        if (info%kvs(idx)%val_type == GGUF_TYPE_FLOAT32 .and. &
            transfer(info%kvs(idx)%f_val,0_int64) == transfer(real(expected,real64),0_int64)) return
      end if
      st = ft_status_err(FT_ERR_FORMAT,"unexpected or missing "//ns//key)
    end subroutine

    subroutine array_header(key,kind_id,n)
      character(*),intent(in) :: key
      integer,intent(in) :: kind_id,n
      if (.not. ft_is_ok(st)) return
      idx = ft_gguf_find_kv(info,key)
      if (idx > 0) then
        associate (kv => info%kvs(idx))
          if (kv%val_type == GGUF_TYPE_ARRAY .and. kv%arr_type == kind_id .and. kv%arr_len == n) return
        end associate
      end if
      st = ft_status_err(FT_ERR_FORMAT,"unexpected or missing array "//key)
    end subroutine

    subroutine vector(key,kind_id,expected)
      character(*),intent(in) :: key
      integer,intent(in) :: kind_id
      integer(int64),intent(in) :: expected(:)
      integer(int8) :: raw(160)
      integer(int64) :: pos,n,x
      integer :: j,width
      logical :: ok
      call array_header(ns//key,kind_id,size(expected))
      if (.not. ft_is_ok(st)) return
      width = 4
      if (kind_id == GGUF_TYPE_BOOL) width = 1
      if (kind_id == GGUF_TYPE_UINT64) width = 8
      n = size(expected,kind=int64)*width
      pos = info%kvs(idx)%arr_data_offset
      if (pos < 0 .or. pos > info%header_end .or. n > size(raw)) then
        st = ft_status_err(FT_ERR_FORMAT,"invalid offset for "//key)
        return
      end if
      if (n > info%header_end-pos) then
        st = ft_status_err(FT_ERR_FORMAT,"array outside header "//key)
        return
      end if
      call ft_stream_seek(stream,pos,st)
      if (.not. ft_is_ok(st)) return
      call ft_stream_read_bytes(stream,raw,n,st)
      if (.not. ft_is_ok(st)) return
      do j = 1,size(expected)
        pos = 1 + (j-1)*width
        ok = .true.
        select case(width)
        case(1)
          x = raw(pos)
        case(4)
          x = ft_decode_u32(raw,pos,info%is_little_endian)
        case default
          call ft_decode_u64_checked(raw,pos,info%is_little_endian,x,ok)
        end select
        if (.not. ok .or. x /= expected(j)) then
          st = ft_status_err(FT_ERR_FORMAT,"unexpected values in "//ns//key)
          return
        end if
      end do
    end subroutine
  end subroutine

  ! A fixed profile bounds the number of lookups and every extent product.
  subroutine ft_qwen4_check_tensors(info,st)
    type(ft_gguf_info_t),intent(in) :: info
    type(ft_status_t),intent(out) :: st
    integer :: layer
    character(2) :: digits
    character(:),allocatable :: prefix
    integer,parameter :: bf = GGML_TYPE_BF16, fp = GGML_TYPE_F32

    st = ft_status_err(FT_ERR_FORMAT,"expected 882 Qwen4 BF16 tensors")
    if (.not. allocated(info%tensors)) return
    if (info%tensor_count /= 882 .or. size(info%tensors) /= 882) return
    st = ft_status_ok()
    call tensor("per_layer_token_embd.weight",bf,[128,160003584])
    call tensor("output.weight",bf,[2048,248320])
    call tensor("token_embd.weight",bf,[2048,248320])
    call tensor("output_hc_norm.weight",fp,[8192])
    call tensor("output_hc_down.weight",bf,[8192,256])
    call tensor("output_hc_up.weight",bf,[256,8192])
    do layer = 0,39
      write(digits,'(i0)') layer
      prefix = "blk."//trim(digits)//"."
      call tensor(prefix//"hc_attn_norm.weight",fp,[8192])
      call tensor(prefix//"ffn_gate_exps.weight",bf,[2048,512,256])
      call tensor(prefix//"ffn_up_exps.weight",bf,[2048,512,256])
      call tensor(prefix//"ffn_down_exps.weight",bf,[512,2048,256])
      call tensor(prefix//"ffn_down_shexp.weight",bf,[512,2048])
      call tensor(prefix//"hc_attn_up.weight",bf,[256,8192])
      call tensor(prefix//"hc_ffn_norm.weight",fp,[8192])
      call tensor(prefix//"ffn_gate_inp.weight",fp,[2048,256])
      call tensor(prefix//"hc_ffn_up.weight",bf,[256,8192])
      call tensor(prefix//"ffn_gate_shexp.weight",bf,[2048,512])
      call tensor(prefix//"ffn_up_shexp.weight",bf,[2048,512])
      call tensor(prefix//"hc_ffn_down_inject.weight",bf,[8192,260])
      call tensor(prefix//"ffn_gate_inp_shexp.weight",fp,[2048,1])
      call tensor(prefix//"hc_attn_down_inject.weight",bf,[8192,260])
      if (mod(layer+1,4) == 0) then
        call tensor(prefix//"indexer.q_proj.weight",bf,[2048,512])
        call tensor(prefix//"indexer.k_proj.weight",bf,[2048,128])
        call tensor(prefix//"attn_output.weight",bf,[4096,2048])
        call tensor(prefix//"attn_k.weight",bf,[2048,512])
        call tensor(prefix//"attn_q.weight",bf,[2048,8192])
        call tensor(prefix//"attn_v.weight",bf,[2048,512])
        call tensor(prefix//"indexer.k_norm.weight",fp,[128])
        call tensor(prefix//"indexer.q_norm.weight",fp,[128])
        call tensor(prefix//"attn_k_norm.weight",fp,[256])
        call tensor(prefix//"attn_q_norm.weight",fp,[256])
      else
        call tensor(prefix//"ssm_conv1d.weight",fp,[4,8192])
        call tensor(prefix//"ssm_out.weight",bf,[4096,2048])
        call tensor(prefix//"attn_qkv_gate.weight",bf,[2048,12288])
        call tensor(prefix//"ssm_beta_alpha.weight",bf,[2048,64])
        call tensor(prefix//"ssm_a",fp,[32])
        call tensor(prefix//"ssm_dt.bias",fp,[32])
        call tensor(prefix//"ssm_norm.weight",fp,[128])
      end if
      if (layer == 1) then
        call tensor(prefix//"ple_key.weight",bf,[2048,8192])
        call tensor(prefix//"ple_norm_query.weight",fp,[8192])
        call tensor(prefix//"ple_value.weight",bf,[2048,2048])
        call tensor(prefix//"ple_conv1d.weight",bf,[4,8192])
        call tensor(prefix//"ple_norm_conv.weight",fp,[8192])
        call tensor(prefix//"ple_norm_key.weight",fp,[8192])
      end if
      if (.not. ft_is_ok(st)) return
    end do
  contains
    subroutine tensor(name,kind_id,shape)
      character(*),intent(in) :: name
      integer,intent(in) :: kind_id,shape(:)
      integer(int64) :: j,ne
      if (.not. ft_is_ok(st)) return
      j = ft_gguf_find_tensor(info,name)
      if (j > 0) then
        associate (t => info%tensors(j))
          ne = product(int(shape,int64))
          if (len(t%name) == len(name) .and. t%ggml_type == kind_id .and. t%n_dims == size(shape) .and. &
              all(t%dims(:size(shape)) == shape) .and. t%n_elements == ne .and. &
              t%n_bytes == ne*merge(2,4,kind_id == bf)) return
        end associate
      end if
      st = ft_status_err(FT_ERR_FORMAT,"missing or unexpected Qwen4 tensor "//name)
    end subroutine
  end subroutine

  ! History is oldest first and ends with the current token. Sequence
  ! boundaries belong to the caller. No hidden history survives a request.
  subroutine ft_qwen4_ple_rows(ids, rows, st)
    integer(int32),intent(in) :: ids(:)
    integer(int64),intent(out) :: rows(16)
    type(ft_status_t),intent(out) :: st
    integer(int64) :: ctx(3), mixed
    integer :: n,h
    rows = 0
    n = size(ids)
    if (n < 1 .or. n > 3 .or. any(ids < 0) .or. any(ids >= vocab)) then
      st = ft_status_err(FT_ERR_INVALID_ARG,"expected one to three Qwen4 text IDs")
      return
    end if
    ctx = ple_eos
    ctx(1) = ids(n)
    if (n >= 2) ctx(2) = ids(n-1)
    if (n == 3 .and. ctx(2) /= ple_eos) ctx(3) = ids(1)
    ! Each product is below 2**63 even for the largest valid token.
    mixed = ieor(ctx(1)*multipliers(1),ctx(2)*multipliers(2))
    do h = 1,16
      if (h == 9) mixed = ieor(mixed,ctx(3)*multipliers(3))
      rows(h) = offsets(h) + mod(mixed,buckets(h))
    end do
    st = ft_status_ok()
  end subroutine

  ! Gather one token's 16 BF16 vectors, retaining the wire bytes for parity.
  ! The caller supplies the inspected table index and open GGUF stream.
  subroutine ft_qwen4_gather(info,stream,table,rows,values,bytes,st)
    type(ft_gguf_info_t),intent(in) :: info
    type(ft_stream_t),intent(inout) :: stream
    integer(int64),intent(in) :: table,rows(16)
    real(real32),intent(out) :: values(128,16)
    integer(int8),intent(out) :: bytes(4096)
    type(ft_status_t),intent(out) :: st
    integer(int8),allocatable :: raw(:)
    integer :: h,k
    integer(int32) :: bits

    st = ft_status_err(FT_ERR_INVALID_ARG,"invalid BF16 embedding table")
    if (.not. allocated(info%tensors)) return
    if (table < 1 .or. table > size(info%tensors,kind=int64)) return
    associate(t => info%tensors(table))
      if (t%ggml_type /= GGML_TYPE_BF16 .or. t%n_dims /= 2 .or. t%dims(1) /= 128) return
      if (any(rows < 0) .or. any(rows >= t%dims(2)) .or. any(rows >= 160003086_int64)) return
    end associate
    do h = 1,16
      call ft_gguf_read_tensor_range_stream(info,stream,table,256*rows(h),256_int64,raw,st)
      if (.not. ft_is_ok(st)) return
      bytes(256*(h-1)+1:256*h) = raw
      do k = 1,128
        bits = ft_decode_u16(raw,2_int64*k-1,info%is_little_endian)
        if (ibits(bits,7,8) == 255) then
          st = ft_status_err(FT_ERR_FORMAT,"nonfinite BF16 embedding value")
          return
        end if
        values(k,h) = ft_bf16_bits_to_f32(bits)
      end do
    end do
  end subroutine
end module ft_qwen4_layout
