! A fixed four-class decision model for read-only signal requests.
! Train on this backbone in memory. No generated text, files or tool calls.
program decision_model
  use, intrinsic :: iso_fortran_env, only: input_unit,output_unit,iostat_end,iostat_eor
  use fortransformer, only: int32,int64,real32,real64,ft_model_t,ft_workspace_t,ft_model_load,ft_model_free, &
    ft_workspace_init,ft_workspace_free,ft_kv_cache_t,ft_kv_cache_init,ft_kv_cache_free,FT_KV_F16, &
    ft_status_t,ft_is_ok,ft_chat_msg_t,ft_chat_format_tokens,FT_CHAT_CHATML,ft_prefill_ref,ft_tokenizer_encode, &
    ft_prefill_features, &
    ft_json_real64,ft_decision_head_t,ft_decision_result_t,ft_decision_fit,ft_decision_predict,ft_decision_tokens
  implicit none
  character(8),parameter :: names(*)=[character(8):: "mean","rms","peak","decline"]
  character(4),parameter :: order(*)=["ABCD","CDAB"]
  character(90),parameter :: train(*)=[character(90):: &
    "Calculate the arithmetic mean of the samples", &
    "What is the average signal level?", &
    "Find the DC offset.", &
    "Sum the values and divide by the sample count.", &
    "Give the mean including the negative readings.", &
    "Average over the complete buffer.", &
    "Measure the RMS.", &
    "Root mean square of the full record please.", &
    "Report effective amplitude.", &
    "Square all samples, take their average, then the square root.", &
    "Compute the RMS level, including DC.", &
    "Return quadratic mean for the whole buffer.", &
    "Show absolute peak.", &
    "What is the maximum absolute sample value?", &
    "Largest magnitude over all readings.", &
    "Take the maximum after applying absolute value.", &
    "Which amplitude is farthest from zero?", &
    "Return the largest unsigned magnitude.", &
    "Minimum sample value please.", &
    "Compute the median of all readings.", &
    "Average the first ten samples only.", &
    "Give me peak-to-peak amplitude.", &
    "Find the mean and RMS together.", &
    "What time does the train leave?"]
  character(90),parameter :: trial(*)=[character(90):: &
    "What DC component do these samples have?", &
    "Estimate the power without taking a root.", &
    "Find the root-mean-square value across the buffer.", &
    "What is the span from minimum to maximum?", &
    "Measure the greatest absolute deviation from zero.", &
    "Get the standard deviation of this record.", &
    "How large is the biggest excursion of either sign?", &
    "Compute RMS after removing the bias.", &
    "Give me the signed mean of the full set.", &
    "Translate the measurements to French.", &
    "What is the quadratic mean of this trace?", &
    "Find the highest magnitude and the average.", &
    "Include every observation in a simple arithmetic average.", &
    "Give me the mean between my two markers.", &
    "Which reading has the greatest absolute value? Give only the magnitude.", &
    "Return the effective amplitude with no DC removal.", &
    "Count how often the absolute value exceeds 3.", &
    "Report the average for channel two only."]
  integer,parameter :: expected(*)=[1,4,2,4,3,4,3,4,1,4,2,4,1,4,3,2,4,4]
  integer,parameter :: count_train=size(train)*size(order), ctx=512
  type(ft_decision_head_t) :: head
  type(ft_decision_result_t) :: learned,baseline
  type(ft_model_t) :: model
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  integer(int32),allocatable :: prev(:),single(:)
  integer(int32) :: token(4),menu(4)
  real(real32),allocatable :: features(:,:)
  integer :: truth(count_train),i,j,k,r,n,rc
  integer(int64) :: hz,a,b,c,d
  character(:),allocatable :: path,query
  logical :: evaluate,head_only
  character(16) :: option
  character(1025) :: line

  if (command_argument_count()<2.or.command_argument_count()>3) &
    error stop "usage: decision_model QWEN3.gguf REQUEST|--stdin|--eval [--head-only]"
  head_only=command_argument_count()==3
  if (head_only) then
    call get_command_argument(3,option,status=rc)
    if (rc/=0.or.option/="--head-only") error stop "expected --head-only"
  end if
  call get_command_argument(1,length=n)
  allocate(character(n)::path)
  call get_command_argument(1,path)
  call get_command_argument(2,length=n)
  if (n<1.or.n>1024) error stop "request must be 1 to 1024 bytes"
  allocate(character(n)::query)
  call get_command_argument(2,query,status=rc)
  if (rc/=0.or.len_trim(query)==0) error stop "empty request"
  evaluate=query=="--eval"
  call system_clock(count_rate=hz)
  if (hz<=0) error stop "clock unavailable"
  call ft_model_load(path,model,st)
  call check()
  if (model%hp%n_ctx<ctx.or.model%hp%n_embd>16384) error stop "unsupported model dimensions"
  call ft_workspace_init(ws,model%hp,st,ctx)
  call check()
  call ft_kv_cache_init(kv,model%hp%n_layers,model%hp%n_kv_heads,model%hp%d_head,ctx,st,FT_KV_F16)
  call check()
  do i=1,4
    call ft_tokenizer_encode(model%tok,order(1)(i:i),.false.,.false.,single,st)
    call check()
    if (size(single)/=1) error stop "single-token labels required"
    if (any(token(:i-1)==single(1))) error stop "duplicate answer ID"
    token(i)=single(1)
  end do
  allocate(features(model%hp%n_embd,count_train),prev(0))
  k=0
  call system_clock(a)
  do r=1,size(order)
    do i=1,size(train)
      call forward(trim(train(i)),order(r))
      k=k+1
      features(:,k)=ws%xb
      truth(k)=1+(i-1)/6
    end do
  end do
  call system_clock(b)
  call ft_decision_fit(head,features,truth,names,st)
  call check()
  call system_clock(c)
  print '(a)', '{"classes":["mean","rms","peak","decline"],"feature_ms":'//ms(b-a)//',"fit_ms":'//ms(c-b)//'}'
  if (evaluate) then
    do r=1,size(order)
      do j=1,4
        menu(j)=token(index(order(1),order(r)(j:j)))
      end do
      do i=1,size(trial)
        call decide(trim(trial(i)),order(r),i,expected(i))
      end do
    end do
  else
    menu=token
    if (query=="--stdin") then
      i=0
      flush(output_unit)
      do
        read(input_unit,'(a)',advance="no",size=n,iostat=rc) line
        if (rc==iostat_end.and.n==0) exit
        if (rc==0.or.n>1024) error stop "request exceeds 1024 bytes"
        if (rc/=iostat_eor.and.rc/=iostat_end) error stop "cannot read request"
        if (len_trim(line(:n))==0) error stop "empty request"
        if (i==huge(i)) error stop "too many requests"
        i=i+1
        call decide(line(:n),order(1),i,0)
        flush(output_unit)
        if (rc==iostat_end) exit
      end do
    else
      call decide(query,order(1),1,0)
    end if
  end if
  call ft_kv_cache_free(kv)
  call ft_workspace_free(ws)
  call ft_model_free(model)
contains
  subroutine forward(request,codes)
    character(*),intent(in) :: request,codes
    type(ft_chat_msg_t) :: messages(2)
    integer(int32),allocatable :: ids(:)
    integer :: pos,shared
    messages(1)=ft_chat_msg_t("system","Choose one operation on the entire stored signal. "// &
      "Answer with exactly one letter. "//codes(1:1)//" = signed mean (DC offset), "// &
      codes(2:2)//" = root mean square (effective amplitude), "//codes(3:3)//" = peak absolute magnitude, "// &
      codes(4:4)//" = decline all other requests including partial data or multiple operations.")
    messages(2)=ft_chat_msg_t("user",request)
    call ft_chat_format_tokens(model%tok,FT_CHAT_CHATML,messages,.true.,ids,st,no_think=.true.)
    call check()
    if (size(ids)<1.or.size(ids)>ctx) error stop "invalid prompt length"
    shared=0
    do pos=1,min(size(prev),size(ids)-1,kv%n_used)
      if (ids(pos)/=prev(pos)) exit
      shared=pos
    end do
    kv%n_used=shared
    if (head_only) then
      call ft_prefill_features(model,kv,ws,ids(shared+1:),st,use_par=.true.,start_pos0=shared)
    else
      call ft_prefill_ref(model,kv,ws,ids(shared+1:),st,use_par=.true.,start_pos0=shared)
    end if
    call check()
    call move_alloc(ids,prev)
  end subroutine

  subroutine decide(request,codes,num,key)
    character(*),intent(in) :: request,codes
    integer,intent(in) :: num,key
    call system_clock(a)
    call forward(request,codes)
    call system_clock(b)
    call ft_decision_predict(head,ws%xb,learned,st)
    call check()
    call system_clock(c)
    if (head_only) then
      write(*,'(a,i0,a,i0,a)') '{"case":',num,',"expected":',key,',"order":"'//codes//'","forward_ms":'//ms(b-a)// &
        ',"head":'//report(learned,c-b)//'}'
      return
    end if
    call ft_decision_tokens(ws%logits,menu,names,baseline,st)
    call check()
    call system_clock(d)
    write(*,'(a,i0,a,i0,a)') '{"case":',num,',"expected":',key,',"order":"'//codes//'","forward_ms":'//ms(b-a)// &
      ',"head":'//report(learned,c-b)//',"tokens":'//report(baseline,d-c)//'}'
  end subroutine

  function report(result,ticks) result(s)
    type(ft_decision_result_t),intent(in) :: result
    integer(int64),intent(in) :: ticks
    character(:),allocatable :: s
    integer :: h
    s='{"label":"'//trim(result%label)//'","reason":"'//trim(result%reason)//'","winner":"'// &
      trim(names(result%winner))//'","ms":'//ms(ticks)//',"margin":'//ft_json_real64(result%margin)// &
      ',"confidence":'//ft_json_real64(result%confidence)//',"menu_mass":'//ft_json_real64(result%menu_mass)//',"p":['
    do h=1,4
      if (h>1) s=s//','
      s=s//ft_json_real64(result%probabilities(h))
    end do
    s=s//']}'
  end function

  function ms(dt) result(s)
    integer(int64),intent(in) :: dt
    character(:),allocatable :: s
    s=ft_json_real64(1000.0_real64*real(dt,real64)/real(hz,real64))
  end function
  subroutine check()
    if (.not.ft_is_ok(st)) error stop st%message
  end subroutine
end program
