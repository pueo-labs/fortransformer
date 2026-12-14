!> Frozen one-token dispatch trial. Writes JSON Lines containing synthetic
!> prompts, exact token IDs, timing and answer keys for offline comparison.
program measure_routing
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int32,int64,real64,ft_model_t,ft_workspace_t,ft_model_load,ft_model_free, &
    ft_workspace_init,ft_workspace_free,ft_kv_cache_t,ft_kv_cache_init,ft_kv_cache_free,FT_KV_F16,FT_KV_F32,FT_KV_Q8_0, &
    ft_status_t,ft_is_ok,ft_chat_msg_t,ft_chat_format_tokens,FT_CHAT_CHATML,ft_prefill_ref,ft_forward_token_ref, &
    ft_tokenizer_encode,ft_tokenizer_detokenize,ft_json_escape,ft_json_real64,ft_sci_signal_stats
  implicit none
  ! Keep these records fixed, including unsupported near misses. The digits
  ! select the semantic action in each label ordering, never a vocabulary ID.
  character(80), parameter :: cases(*)=[character(80) :: &
    "Find the signed average across this entire trace.", &
    "Give the RMS of all the stored readings.", &
    "Report the largest magnitude present anywhere in the trace.", &
    "Give the variance of the stored readings.", &
    "Estimate the steady DC level using every sample.", &
    "Give the distance of the most extreme sample from zero.", &
    "Find the square root of the mean of all squared readings.", &
    "Compare the average with my chosen limit.", &
    "Find the largest positive sample.", &
    "What is the average before taking any absolute values?", &
    "Report the waveform's effective amplitude including its DC bias.", &
    "Compute the maximum of the absolute values in this trace.", &
    "Give me the RMS for my chosen time interval.", &
    "Count the readings above the alarm threshold.", &
    "Summarize yesterday's meeting in a sentence.", &
    "What is the capital of Portugal?", &
    "Find both the average and the highest magnitude.", &
    "Give the average energy per sample. Do not take the square root."]
  character(*), parameter :: truth="123413244123444444"
  character(4), parameter :: mapping(2)=["ABCD","CDAB"]
  integer, parameter :: n=size(cases), total=n*size(mapping)
  type(ft_model_t) :: model
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_chat_msg_t) :: messages(2)
  type(ft_status_t) :: st
  character(:),allocatable :: path,rendered,policy
  integer :: ctx,kv_type,prompt_tokens
  character(3) :: kv_name
  logical :: long_run
  character(4) :: codes
  character(16) :: option
  character :: decision,label
  integer(int32),allocatable :: ids(:),prev(:),single(:),reference(:,:)
  integer(int32) :: labels(4),winner
  integer(int64) :: rate,t0,t1,t2,t3,t4,t5
  integer :: i,j,k,r,pass,step,length,expected,shared
  real(real64),allocatable :: signal(:)
  real(real64) :: mean,rms,peak

  if (command_argument_count()<1.or.command_argument_count()>7) &
    error stop "usage: measure_routing QWEN3.gguf [--long [--prefix 4|64|512]] [--kv-f32|--kv-q8] [--ctx N]"
  long_run=.false.
  ctx=0
  prompt_tokens=0
  kv_type=FT_KV_F16
  kv_name="f16"
  j=2
  do while(j<=command_argument_count())
    call get_command_argument(j,option,status=i)
    if (i/=0) error stop "invalid option"
    select case(option)
    case("--long")
      long_run=.true.
    case("--ctx")
      j=j+1
      call get_command_argument(j,option,status=i)
      if (i/=0.or.len_trim(option)<1.or.verify(trim(option),"0123456789")/=0) error stop "expected context size"
      read(option,*,iostat=i) ctx
      if (i/=0) error stop "invalid context size"
      if (ctx<128.or.ctx>8192) error stop "context must be 128 to 8192"
    case("--prefix")
      if (prompt_tokens/=0) error stop "duplicate prefix length"
      j=j+1
      call get_command_argument(j,option,status=i)
      if (i/=0) error stop "missing prefix length"
      select case(option)
      case("4","64","512")
        read(option,*) prompt_tokens
      case default
        error stop "prefix must be 4, 64 or 512"
      end select
    case("--kv-f32","--kv-q8")
      if (kv_type/=FT_KV_F16) error stop "choose only one KV type"
      kv_type=merge(FT_KV_F32,FT_KV_Q8_0,option=="--kv-f32")
      kv_name=merge("f32","q8 ",kv_type==FT_KV_F32)
    case default
      error stop "expected --long, --prefix, --kv-f32, --kv-q8 or --ctx"
    end select
    j=j+1
  end do
  if (ctx==0) ctx=merge(1024,512,long_run)
  if (prompt_tokens/=0.and..not.long_run) error stop "--prefix requires --long"
  if (prompt_tokens==0) prompt_tokens=512
  if (long_run.and.ctx<prompt_tokens+128) error stop "need room for the prompt and 128 decode steps"
  if (len(truth)/=n) error stop "answer count"
  call get_command_argument(1,length=length)
  allocate(character(length)::path)
  call get_command_argument(1,path)
  call system_clock(t0,rate)
  if (rate<=0) error stop "clock unavailable"
  call ft_model_load(path,model,st)
  call check()
  call system_clock(t1)
  if (model%hp%n_ctx<ctx) error stop "model context too small"
  call ft_workspace_init(ws,model%hp,st,ctx)
  call check()
  call ft_kv_cache_init(kv,model%hp%n_layers,model%hp%n_kv_heads,model%hp%d_head,ctx,st,kv_type)
  call check()
  if (long_run) then
    call sustained()
  else
    call route()
  end if
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)
contains
  subroutine route()
    do j=1,4
      call ft_tokenizer_encode(model%tok,mapping(1)(j:j),.false.,.false.,single,st)
      call check()
      if (size(single)/=1) error stop "expected one token for each label"
      if (any(labels(:j-1)==single(1))) error stop "duplicate label ID"
      labels(j)=single(1)
    end do
    write(*,'(a,i0,a)') '{"load_ms":'//ms(t1-t0)//',"context":',ctx,',"kv":"'//trim(kv_name)//'"}'
    allocate(prev(0),reference(model%hp%n_vocab,total),signal(2**20))
    signal=1.0_real64
    signal(1::4)=-3.0_real64
    do pass=1,2
      do step=1,total
        i=mod(step-1,n)+1
        r=1+(step-1)/n
        codes=mapping(r)
        expected=index("1234",truth(i:i))
        call system_clock(t0)
        policy="Select one tool to analyze a sampled signal. Reply with exactly one capital letter. "// &
          codes(1:1)//" computes the arithmetic mean (signed DC offset). "// &
          codes(2:2)//" computes the root mean square (RMS amplitude). "// &
          codes(3:3)//" computes the peak absolute magnitude (largest excursion from zero). "// &
          codes(4:4)//" declines any other request, including missing tools. "// &
          "The signal is already in memory. Do not ask for samples or calculate the result. "// &
          "Examples: average level -> "//codes(1:1)//", effective amplitude -> "//codes(2:2)// &
          ", absolute peak -> "//codes(3:3)//", median -> "//codes(4:4)//"."
        messages(1)=ft_chat_msg_t("system",policy)
        messages(2)=ft_chat_msg_t("user",trim(cases(i)))
        call ft_chat_format_tokens(model%tok,FT_CHAT_CHATML,messages,.true.,ids,st,no_think=.true.)
        call check()
        if (size(ids)<1.or.size(ids)>ctx) error stop "bad prompt length"
        shared=0
        if (pass==2.and.step>1) then
          do k=1,min(size(ids)-1,size(prev),kv%n_used)
            if (ids(k)/=prev(k)) exit
            shared=k
          end do
        end if
        kv%n_used=shared
        call system_clock(t1)
        call ft_prefill_ref(model,kv,ws,ids(shared+1:),st,use_par=.true.,start_pos0=shared)
        call check()
        call system_clock(t2)
        winner=maxloc(ws%logits,dim=1,kind=int32)-1
        decision="?"
        do j=1,4
          if (winner==labels(j)) decision=mapping(1)(j:j)
        end do
        call system_clock(t3)
        if (.not.all(ieee_is_finite(ws%logits))) error stop "nonfinite logits"
        if (pass==1) then
          reference(:,step)=transfer(ws%logits,[0_int32])
        else
          if (any(reference(:,step)/=transfer(ws%logits,[0_int32]))) error stop "cached logits differ"
        end if

        ! Independently time a known operation without any model decision.
        ! The routine reports three statistics in a single call.
        call system_clock(t4)
        call ft_sci_signal_stats(signal,mean,rms,peak,st)
        call system_clock(t5)
        call check()
        if (max(abs(mean),abs(rms-sqrt(3.0_real64)),abs(peak-3))>32*epsilon(mean)) error stop "statistics"
        call ft_tokenizer_detokenize(model%tok,ids,rendered,st,include_special=.true.)
        call check()
        label=codes(expected:expected)
        write(*,'(a,i0,a,i0,a,i0,a,i0,a)',advance="no") '{"pass":',pass,',"case":',step,',"tokens":',size(ids), &
          ',"shared":',shared,',"labels":"'//codes//'","expected":"'//label//'","decision":"'//decision// &
          '","prepare_ms":'//ms(t1-t0)//',"prefill_ms":'//ms(t2-t1)//',"ttft_ms":'//ms(t3-t0)// &
          ',"direct_ms":'//ms(t5-t4)//',"prompt":"'//ft_json_escape(rendered)//'","ids":['
        write(*,'(*(i0,:,","))',advance="no") ids
        write(*,'(a)') ']}'
        call move_alloc(ids,prev)
      end do
    end do
  end subroutine
  ! A separate raw continuation trial, independent of the choice task.
  subroutine sustained()
    integer :: m,rep
    integer(int32) :: baseline(129),generated(129)
    character(3) :: digits
    rendered=""
    do m=100,99+prompt_tokens/4
      write(digits,'(i0)') m
      rendered=rendered//" "//trim(digits)
    end do
    call ft_tokenizer_encode(model%tok,rendered,.false.,.false.,ids,st)
    call check()
    if (size(ids)/=prompt_tokens) error stop "unexpected Qwen3 prompt length"
    write(*,'(a,i0,a)',advance="no") '{"kv":"'//trim(kv_name)//'","context":',ctx, &
      ',"prompt":"'//ft_json_escape(rendered)//'","ids":['
    write(*,'(*(i0,:,","))',advance="no") ids
    write(*,'(a)') ']}'
    do rep=0,3
      kv%n_used=0
      call system_clock(t0)
      call ft_prefill_ref(model,kv,ws,ids,st,use_par=.true.,start_pos0=0)
      call check()
      call system_clock(t1)
      do m=1,size(generated)
        if (.not.all(ieee_is_finite(ws%logits))) error stop "nonfinite continuation"
        generated(m)=maxloc(ws%logits,dim=1,kind=int32)-1
        if (m==size(generated)) exit
        call ft_forward_token_ref(model,kv,ws,generated(m),size(ids)+m-1,st,use_par=.true.)
        call check()
      end do
      call system_clock(t2)
      if (rep==0) baseline=generated
      if (any(generated/=baseline)) error stop "unstable continuation"
      write(*,'(a,i0,a)',advance="no") '{"rep":',rep,',"prefill_ms":'//ms(t1-t0)//',"decode_ms":'//ms(t2-t1)//',"ids":['
      write(*,'(*(i0,:,","))',advance="no") generated
      write(*,'(a)') ']}'
    end do
  end subroutine

  function ms(ticks) result(s)
    integer(int64),intent(in) :: ticks
    character(:),allocatable :: s
    s=ft_json_real64(1000.0_real64*real(ticks,real64)/real(rate,real64))
  end function
  subroutine check()
    if (.not.ft_is_ok(st)) error stop st%message
  end subroutine
end program measure_routing
