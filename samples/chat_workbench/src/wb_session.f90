module wb_session
  use fortransformer, only: ft_sha256_string, ft_chat_msg_t, ft_bb_post
  use hi_packet, only: hi_packet_t
  use wb_review
  implicit none
  private
  integer, parameter :: max_events=60, max_reply=16384
  integer, parameter, public :: max_input=2048
  character(*), parameter :: magic="FTCHAT01"
  type :: event_t
    integer :: who=0
    character(:), allocatable :: command, question, reply
  end type
  type, public :: session_t
    type(review_t) :: task
    integer :: count=0
    type(event_t) :: events(max_events)
  end type
  public :: dispatch, history, save_session, open_session, report, safe_text
contains
  function safe_text(s) result(out)
    character(*), intent(in) :: s
    character(len(s)) :: out
    integer :: i,c
    out=s
    do i=1,len(s)
      c=iachar(s(i:i))
      if ((c<32 .and. c/=10) .or. c==127) out(i:i)=" "
    end do
  end function

  function report(t) result(s)
    type(review_t), intent(in) :: t
    character(:), allocatable :: s
    integer :: i
    s=review_status(t)
    do i=researcher,verifier
      associate(c=>t%card(i))
        if (c%revision==0) cycle
        s=s//new_line(" ")//"  "//trim(names(c%owner))//" r"//number(c%revision)//" | "//trim(c%status)// &
          " | "//trim(c%verdict)//" "//cite(c%source)//" | "//number(c%remaining)//" actions left at commit"
      end associate
    end do
  end function

  ! Only accepted state changes become events. File operations and display
  ! commands never enter the replay vocabulary.
  subroutine dispatch(pkt,s,line,ok)
    type(hi_packet_t), intent(in) :: pkt
    type(session_t), intent(inout) :: s
    character(*), intent(in) :: line
    logical, intent(out) :: ok
    character(:), allocatable :: cmd,arg
    integer :: k,who
    ok=.false.
    if (len_trim(line)==0 .or. len(line)>max_input .or. s%count>=max_events) return
    if (line/=safe_text(line) .or. index(line,new_line(" "))/=0) return
    k=index(line//" "," ")
    if (k<=1) return
    cmd=line(:k-1)
    arg=trim(adjustl(line(min(k+1,len(line)+1):)))
    who=0
    associate(t=>s%task)
      select case(cmd)
      case("/team")
        if (t%revision/=0 .or. (arg/="P-17" .and. arg/="V-04" .and. arg/="P-99")) return
        t%revision=1
        t%target=arg
        call ft_bb_post(t%board,1,"lead","question","Review "//arg)
      case("/draft","/resolve")
        if (cmd=="/resolve" .and. arg/="") return
        call revise(t,arg,cmd=="/resolve",ok)
        if (.not.ok) return
      case("/finish")
        if (arg/="") return
        call finish(t,ok)
        if (.not.ok) return
      case("/stop","/resume")
        if (arg/="" .or. t%revision==0 .or. t%done .or. t%failed) return
        if (t%paused .eqv. (cmd=="/stop")) return
        t%paused=cmd=="/stop"
      case default
        if (t%paused .or. t%failed) return
        if (cmd(1:1)=="@") then
          if (t%revision==0 .or. arg=="") return
          select case(cmd)
          case("@lead")
            who=lead
          case("@researcher")
            who=researcher
          case("@verifier")
            who=verifier
          case default
            return
          end select
        else
          if (cmd(1:1)=="/") return
          who=merge(lead,chat,t%revision>0)
          arg=trim(line)
        end if
        if (who>=researcher) call inspect_sources(pkt,t,who)
      end select
      s%count=s%count+1
      associate(ev=>s%events(s%count))
        ev%command=trim(line)
        ev%who=who
        ev%question=arg
        ev%reply=""
        if (who==chat) ev%reply="Offline walkthrough. Use /team P-17 to review a source or --model for local chat."
        if (who==lead) ev%reply=review_status(t)
        if (who>=researcher) then
          associate(c=>t%card(who))
            ev%reply=trim(c%status)//" | "//trim(c%verdict)//" "//cite(c%source)
          end associate
        end if
      end associate
    end associate
    ok=.true.
  end subroutine

  ! Build exactly one thread. Shared evidence consists of host-checked
  ! references, never a different speaker's private messages.
  subroutine history(pkt,s,m)
    type(hi_packet_t), intent(in) :: pkt
    type(session_t), intent(in) :: s
    type(ft_chat_msg_t), allocatable, intent(out) :: m(:)
    integer :: i,n,who,k
    who=s%events(s%count)%who
    n=0
    do i=1,s%count
      if (s%events(i)%who==who) n=n+1
    end do
    k=merge(0,1,who==chat)
    allocate(m(2*n-1+k))
    if (k==1) then
      m(1)%role="system"
      m(1)%content="You are the "//trim(names(who))//". Advisory review of "//trim(s%task%target)//"."
      if (who==lead) then
        m(1)%content=m(1)%content//" "//report(s%task)
      else
        m(1)%content=m(1)%content//" Original evidence: "//source_line(pkt,s%task%card(who)%source)
      end if
    end if
    do i=1,s%count
      if (s%events(i)%who/=who) cycle
      k=k+1
      m(k)%role="user"
      m(k)%content=s%events(i)%question
      if (i==s%count) exit
      k=k+1
      m(k)%role="assistant"
      m(k)%content=s%events(i)%reply
    end do
  end subroutine

  function field(value) result(s)
    character(*), intent(in) :: value
    character(:), allocatable :: s
    character(6) :: digits
    write(digits,'(i6.6)') len(value)
    s=digits//value
  end function

  function encoded(pkt,s,model) result(buf)
    type(hi_packet_t), intent(in) :: pkt
    type(session_t), intent(in) :: s
    character(*), intent(in) :: model
    character(:), allocatable :: buf
    integer :: i
    buf=magic//field(pkt%packet_digest)//field(model)
    do i=1,s%count
      buf=buf//field(s%events(i)%command)//field(s%events(i)%reply)
    end do
    buf=buf//s%task%card(researcher)%receipt//s%task%card(verifier)%receipt//field(report(s%task))
  end function

  subroutine save_session(path,pkt,s,model,ok)
    character(*), intent(in) :: path,model
    type(hi_packet_t), intent(in) :: pkt
    type(session_t), intent(in) :: s
    logical, intent(out) :: ok
    character(:), allocatable :: buf
    character(64) :: sha
    integer :: u,ios,rc,i
    ok=.false.
    do i=1,s%count
      if (len(s%events(i)%reply)>max_reply) return
    end do
    buf=encoded(pkt,s,model)
    call ft_sha256_string(buf,sha)
    open(newunit=u,file=path,status="new",access="stream",form="unformatted",action="write",iostat=ios)
    if (ios/=0) return
    write(u,iostat=ios) sha,field(number(s%count)),buf
    close(u,iostat=rc)
    ok=ios==0 .and. rc==0
  end subroutine

  subroutine take(buf,pos,limit,value,ok)
    character(*), intent(in) :: buf
    integer, intent(inout) :: pos
    integer, intent(in) :: limit
    character(:), allocatable, intent(out) :: value
    logical, intent(out) :: ok
    integer :: n
    ok=.false.
    if (pos+5>len(buf)) return
    if (verify(buf(pos:pos+5),"0123456789")/=0) return
    read(buf(pos:pos+5),'(i6)') n
    pos=pos+6
    if (n>limit .or. pos+n>len(buf)+1) return
    value=buf(pos:pos+n-1)
    pos=pos+n
    ok=.true.
  end subroutine

  subroutine open_session(path,pkt,s,model,ok)
    character(*), intent(in) :: path,model
    type(hi_packet_t), intent(in) :: pkt
    type(session_t), intent(inout) :: s
    logical, intent(out) :: ok
    type(session_t) :: trial
    character(64) :: sha
    character(:), allocatable :: buf,token,header
    integer :: u,ios,i,n,pos,start
    integer(kind=selected_int_kind(18)) :: bytes
    logical :: valid
    ok=.false.
    open(newunit=u,file=path,status="old",access="stream",form="unformatted",action="read",iostat=ios)
    if (ios/=0) return
    inquire(unit=u,size=bytes,iostat=ios)
    if (ios/=0) then
      close(u)
      return
    end if
    if (bytes<80 .or. bytes>1200000) then
      close(u)
      return
    end if
    allocate(character(int(bytes))::buf)
    read(u,iostat=ios) buf
    close(u)
    if (ios/=0) return
    pos=65
    call take(buf,pos,2,token,valid)
    if (.not.valid) return
    if (len(token)<1 .or. verify(token,"0123456789")/=0) return
    read(token,'(i2)') n
    if (n>max_events .or. token/=number(n)) return
    start=pos
    call ft_sha256_string(buf(start:),sha)
    if (sha/=buf(:64)) return
    header=magic//field(pkt%packet_digest)//field(model)
    if (start+len(header)>len(buf)+1) return
    pos=start+len(header)
    if (header/=buf(start:pos-1)) return
    do i=1,n
      call take(buf,pos,max_input,token,valid)
      if (.not.valid) return
      call dispatch(pkt,trial,token,valid)
      if (.not.valid) return
      call take(buf,pos,max_reply,trial%events(i)%reply,valid)
      if (.not.valid) return
    end do
    token=encoded(pkt,trial,model)
    if (len(token)/=len(buf)-start+1 .or. token/=buf(start:)) return
    s=trial
    ok=.true.
  end subroutine
end module
