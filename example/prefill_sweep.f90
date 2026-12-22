! Run with a dense Q8_0 or Q4_K_M model. Timings exclude model loading and hashing.
program prefill_sweep
  use iso_fortran_env, only: int8,int16,int32,int64,real32,real64,output_unit
  use fortransformer, only: ft_status_t,ft_is_ok,ft_model_t,ft_model_load,ft_workspace_t,ft_workspace_init, &
    ft_kv_cache_t,ft_kv_cache_init,ft_kv_cache_reset,ft_prefill_ref,ft_sha256_file
  use ft_gguf, only: GGML_TYPE_Q8_0,GGML_TYPE_Q4_K
  use ft_quant_ref, only: ft_quantize_q8_0_ref
  use ft_kernels_par, only: ft_matmul_q8_0_dc,ft_matmul_q4_k_dc, ft_quantize_q8_k_wide
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  type(ft_model_t) :: m
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  integer, parameter :: widths(*)=[64,1,8,32], lengths(*)=[11,67]
  integer(int32) :: ids(67)
  integer(int32), allocatable :: last(:)
  real(real32), allocatable :: keys(:,:,:,:), values(:,:,:,:)
  integer(int64) :: a,b,c,hz,layers,head,traffic,work,packing,dim
  integer :: i,j,l,n,r,w,t,choice
  character(len=1024) :: file
  character(len=64) :: digest
  if (command_argument_count()/=1) error stop "usage: prefill_sweep model.gguf"
  call get_command_argument(1,file,status=i)
  if (i/=0) error stop "model path"
  call ft_sha256_file(trim(file),digest,st)
  call check()
  print '(a)',digest
  call ft_model_load(trim(file),m,st)
  call check()
  if (m%hp%n_experts/=0 .or. m%hp%n_ctx<size(ids)) error stop "need dense model with context >=67"
  call ft_kv_cache_init(kv,m%hp%n_layers,m%hp%n_kv_heads,m%hp%d_head,size(ids),st)
  call check()
  call ft_workspace_init(ws,m%hp,st,size(ids))
  call check()
  ids=[(int(mod(17*i+3,m%hp%n_vocab),int32),i=1,size(ids))]
  allocate(last(m%hp%n_vocab))
  allocate(keys,mold=kv%k)
  allocate(values,mold=kv%v)
  layers=0
  do l=1,m%hp%n_layers
    associate(h=>m%layers(l))
      if (.not. allocated(h%wq%raw)) error stop "quantized projections required"
      layers=layers+size(h%wq%raw,kind=int64)+size(h%wk%raw,kind=int64)+size(h%wv%raw,kind=int64)+ &
        size(h%wo%raw,kind=int64)+size(h%wgate%raw,kind=int64)+size(h%wup%raw,kind=int64)+size(h%wdown%raw,kind=int64)
    end associate
  end do
  if (m%hp%tied_embeddings) then
    head=size(m%token_embd%raw,kind=int64)
  else
    head=size(m%output_weight%raw,kind=int64)
  end if
  call system_clock(count_rate=hz)
  if (hz<=0) error stop "no clock"
  print '(a,2i14)',"projection bytes per sweep and final head ",layers,head
  print '(a)',"tokens width repetition modeled_B scratch_B pack_B first_id prefill_ms first_token_ms"
  do j=1,size(lengths)
    n=lengths(j)
    do i=1,size(widths)
      w=widths(i)
      t=min(n,w)
      dim=max(ws%n_embd,ws%n_ff,ws%q_dim)
      packing=t*(2*dim+4*((dim+31)/32+17*((dim+255)/256)))
      work=packing+4_int64*t*(3*ws%n_embd+2*ws%q_dim+2*ws%kv_dim+3*ws%n_ff+ &
        2*max(1,ws%n_rot/2)+n*m%hp%n_heads)
      if (w==1) then
        packing=0; work=0
      end if
      traffic=layers*((n+w-1)/w)+head
      do r=0,2
        call ft_kv_cache_reset(kv)
        call system_clock(a)
        call ft_prefill_ref(m,kv,ws,ids(:n),st,use_par=.true.,tile_size=w)
        call system_clock(b)
        call check()
        choice=maxloc(ws%logits,dim=1)-1
        call system_clock(c)
        if (kv%n_used/=n .or. .not.all(ieee_is_finite(ws%logits))) error stop "incomplete prefill"
        if (i==1 .and. r==0) then
          last=transfer(ws%logits,last)
          keys(:,:,:n,:)=kv%k(:,:,:n,:)
          values(:,:,:n,:)=kv%v(:,:,:n,:)
        end if
        if (any(last/=transfer(ws%logits,last))) error stop "logits changed"
        if (.not. identical(keys(:,:,:n,:),kv%k(:,:,:n,:))) error stop "keys changed"
        if (.not. identical(values(:,:,:n,:),kv%v(:,:,:n,:))) error stop "values changed"
        print '(7(i0,1x),2(f12.3,1x))',n,w,r,traffic,work,packing,choice,1d3*(b-a)/hz,1d3*(c-a)/hz
        flush(output_unit)
      end do
    end do
  end do
  call packed_control()
contains
  subroutine check()
    if (.not.ft_is_ok(st)) error stop st%message
  end subroutine check

  logical function identical(x,y)
    real(real32),intent(in):: x(:,:,:,:),y(:,:,:,:)
    identical=all(transfer(x,[0_int32])==transfer(y,[0_int32]))
  end function identical

  subroutine packed_control()
    integer,parameter :: nb=11,reps=20
    real(real32),allocatable :: x(:,:),y(:,:),sc(:,:)
    integer(int8),allocatable :: q(:,:)
    integer(int16),allocatable :: qk(:,:)
    integer(int32),allocatable :: bs(:,:)
    integer :: u,v,d,col
    real(real64) :: elapsed(2)
    real(real32) :: checksum(2)
    associate(h=>m%layers(1)%wq)
      d=h%n_in
      if (h%n_out<reps) error stop "need at least 20 outputs"
      if (h%ggml_type/=GGML_TYPE_Q8_0 .and. h%ggml_type/=GGML_TYPE_Q4_K) error stop "unsupported wq"
      allocate(x(d,nb),y(h%n_out,nb),sc(d/32,nb),q(d,nb),qk(d,nb),bs(d/16,nb))
      do col=1,nb
        x(:,col)=ws%xb(:d)*real(col,real32)
      end do
      do u=1,2
        checksum(u)=0
        call system_clock(a)
        do v=1,reps
          if (u==1) then
            do col=1,nb
              if (h%ggml_type==GGML_TYPE_Q8_0) then
                call ft_quantize_q8_0_ref(x(:,col),d,sc(:,col),q(:,col))
              else
                call ft_quantize_q8_k_wide(x(:,col),d,sc(:,col),qk(:,col),bs(:,col))
              end if
            end do
          end if
          if (h%ggml_type==GGML_TYPE_Q8_0) then
            call ft_matmul_q8_0_dc(y,h%raw,d,h%n_out,h%is_le,sc,q,nb)
          else
            call ft_matmul_q4_k_dc(y,h%raw,d,h%n_out,h%is_le,sc,qk,bs,nb)
          end if
          checksum(u)=checksum(u)+y(v,mod(v,nb)+1)
        end do
        call system_clock(b)
        elapsed(u)=1d3*(b-a)/hz/reps
      end do
      if (abs(checksum(1)-checksum(2))>0) error stop "packed control"
      print '(a,i0,a,2f12.4)',"Wq type ",h%ggml_type," pack+project vs prepacked ms ",elapsed
    end associate
  end subroutine packed_control
end program prefill_sweep
