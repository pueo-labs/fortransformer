program chat_workbench
  use iso_fortran_env, only: input_unit, output_unit, iostat_eor
  use fortransformer, only: int32, ft_model_t, ft_kv_cache_t, ft_workspace_t, ft_status_t, ft_is_ok, &
    ft_model_load, ft_workspace_init, ft_kv_cache_init, ft_kv_cache_reset, ft_sha256_file, &
    ft_chat_msg_t, ft_chat_detect_template, ft_chat_format_tokens, ft_tokenizer_encode, &
    ft_tokenizer_detokenize, ft_generate_greedy_ref, ft_gen_stats_t
  use hi_packet, only: hi_packet_t, hi_build_synthetic_p17_packet
  use wb_review
  use wb_session
  implicit none
  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_status_t) :: st
  type(hi_packet_t) :: pkt
  type(session_t) :: s
  character(max_input+1) :: line
  character(64) :: identity
  character(:), allocatable :: path
  integer :: ios,n,who,i,ctx,last_thread,fmt
  logical :: live,ok
  integer(int32), allocatable :: cached(:)
  live=.false.
  identity="scripted"
  ctx=0
  last_thread=0
  allocate(cached(0))
  call hi_build_synthetic_p17_packet(pkt)
  if (command_argument_count()>0) then
    call get_command_argument(1,line)
    if (line/="--model" .or. command_argument_count()/=2) then
      print '(a)',"Usage: chat_workbench [--model local.gguf]"
      if (line=="--help") stop
      error stop 1
    end if
    call get_command_argument(2,length=n)
    allocate(character(n)::path)
    call get_command_argument(2,path)
    call ft_sha256_file(path,identity,st)
    if (.not.ft_is_ok(st)) error stop "Cannot read local model"
    call ft_model_load(path,model,st)
    if (.not.ft_is_ok(st)) error stop "Cannot load local GGUF"
    ctx=min(model%hp%n_ctx,2048)
    call ft_kv_cache_init(kv,model%hp%n_layers,model%hp%n_kv_heads,model%hp%d_head,ctx,st)
    if (.not.ft_is_ok(st)) error stop "Cache initialization failed"
    call ft_workspace_init(ws,model%hp,st,max_ctx=ctx)
    if (.not.ft_is_ok(st)) error stop "Workspace initialization failed"
    fmt=ft_chat_detect_template(model%tok)
    live=.true.
    print '(a)',"Local model  "//safe_text(path)//"  SHA256 "//identity(:12)//"  context 0/"//number(ctx)
  else
    print '(a)',"Scripted walkthrough | no weights | no token context"
  end if
  print '(a)',"Chat | no sources | /help for commands | /quit to exit"
  do
    write(output_unit,'(a)',advance="no") "you> "
    flush(output_unit)
    read(input_unit,'(a)',advance="no",iostat=ios,size=n) line
    if (ios==0) then
      read(input_unit,'(a)',iostat=ios) line
      print '(a)',"Line too long. Limit 2048 bytes."
      cycle
    end if
    if (ios/=iostat_eor) exit
    line=adjustl(line)
    if (len_trim(line)==0) cycle
    select case(trim(line))
    case("/quit")
      exit
    case("/help")
      print '(a)',"Chat with one local model. /team P-17, /team V-04 or /team P-99 starts a synthetic review.", &
        "Talk to the lead or use @researcher MESSAGE and @verifier MESSAGE.", &
        "/draft VERDICT   /status   /show   /show researcher   /stop   /resume   /resolve   /finish", &
        "/save NEW_PATH writes a private transcript. /open PATH replaces this session. /history   /new   /quit"
    case("/new")
      s=session_t()
      last_thread=0
      print '(a)',"New chat | no sources"
    case("/status")
      print '(a)',report(s%task)
    case("/history")
      do i=1,s%count
        print '(a)',"you> "//safe_text(s%events(i)%command)
        who=s%events(i)%who
        if (who/=0) print '(a)',trim(names(who))//"> "//safe_text(s%events(i)%reply)
      end do
    case("/show","/show verifier","/show researcher")
      who=verifier
      if (line=="/show researcher" .or. (line=="/show" .and. s%task%card(verifier)%revision==0)) who=researcher
      print '(a)',source_line(pkt,s%task%card(who)%source)
    case default
      if (line(:6)=="/save ") then
        call save_session(trim(adjustl(line(7:))),pkt,s,identity,ok)
        if (ok) then
          print '(a)',"Saved private transcript."
        else
          print '(a)',"Save failed. Use a new writable path."
        end if
      else if (line(:6)=="/open ") then
        call open_session(trim(adjustl(line(7:))),pkt,s,identity,ok)
        if (ok) then
          last_thread=0
          print '(a)',"Reopened "//number(s%count)//" events | "//report(s%task)
        else
          print '(a)',"Open failed. Check file, model, packet and checksum. Current session unchanged."
        end if
      else
        call dispatch(pkt,s,trim(line),ok)
        if (.not.ok) then
          print '(a)',"Turn refused. Check /help and /status. Session "//number(s%count)//"/60."
          print '(a)',report(s%task)
          cycle
        end if
        who=s%events(s%count)%who
        if (who>0 .and. .not.s%task%failed) then
          if (live) then
            call generate(who)
          else
            print '(a)',trim(names(who))//"> "//s%events(s%count)%reply
          end if
        end if
        if (s%task%revision>0) print '(a)',report(s%task)
      end if
    end select
  end do
  print '(a)',"Session ended."
contains
  subroutine generate(role)
    integer, intent(in) :: role
    type(ft_chat_msg_t), allocatable :: m(:)
    integer(int32), allocatable :: ids(:),generated(:)
    character(:), allocatable :: prompt,reply,reason
    type(ft_gen_stats_t) :: stats
    integer :: j,shared,limit
    allocate(m(0))
    call history(pkt,s,m)
    if (fmt/=0) then
      call ft_chat_format_tokens(model%tok,fmt,m,.true.,ids,st,no_think=.true.)
    else
      prompt=""
      do j=1,size(m)
        prompt=prompt//m(j)%role//": "//m(j)%content//new_line(" ")
      end do
      call ft_tokenizer_encode(model%tok,prompt//"assistant:",model%tok%add_bos_default,.false.,ids,st)
    end if
    s%events(s%count)%reply=""
    if (.not.ft_is_ok(st)) then
      print '(a)',"Prompt encoding failed."
      return
    end if
    limit=min(64,ctx-size(ids))
    if (limit<1) then
      print '(a)',"Context full ("//number(size(ids))//"/"//number(ctx)//"). /save then /new to restart."
      return
    end if
    shared=0
    if (role==last_thread) then
      do j=1,min(size(ids)-1,size(cached),kv%n_used)
        if (ids(j)/=cached(j)) exit
        shared=j
      end do
    end if
    if (shared==0) call ft_kv_cache_reset(kv)
    kv%n_used=shared
    last_thread=0
    write(output_unit,'(a)',advance="no") trim(names(role))//"> "
    call ft_generate_greedy_ref(model,kv,ws,ids(shared+1:),limit,generated,st,use_par=.true., &
                                start_pos0=shared,on_token=stream,gen_stats=stats)
    print '(a)',""
    if (.not.ft_is_ok(st)) then
      print '(a)',"Generation failed. No reply committed."
      return
    end if
    call ft_tokenizer_detokenize(model%tok,generated,reply,st)
    if (.not.ft_is_ok(st)) then
      print '(a)',"Reply decoding failed."
      return
    end if
    cached=[ids,generated(:max(0,size(generated)-1))]
    last_thread=role
    s%events(s%count)%reply=reply
    reason="reply limit"
    if (limit<64) reason="context limit"
    if (stats%stopped_by_eog) reason="end of generation"
    if (stats%stopped_by_cb) reason="output stopped"
    print '(a)',"context "//number(size(ids)+size(generated))//"/"//number(ctx)//" | "//reason
  end subroutine

  subroutine stream(token_id,piece,cancel)
    integer(int32), intent(in) :: token_id
    character(*), intent(in) :: piece
    logical, intent(inout) :: cancel
    integer :: rc
    if (token_id< -1) return
    write(output_unit,'(a)',advance="no",iostat=rc) safe_text(piece)
    cancel=rc/=0
    flush(output_unit)
  end subroutine
end program
