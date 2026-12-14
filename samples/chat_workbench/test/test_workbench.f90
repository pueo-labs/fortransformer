program test_workbench
  use fortransformer, only: ft_chat_msg_t, ft_is_ok, ft_status_t
  use hi_packet, only: hi_packet_t, hi_build_synthetic_p17_packet
  use hi_harness, only: hi_action_t, hi_budget_t, hi_run_result_t, HI_ACT_READ, HI_ACT_NEIGHBORS, HI_ACT_SUBMIT, &
                         hi_run_scripted_loop
  use wb_review
  use wb_session
  implicit none
  type(hi_packet_t) :: pkt
  type(session_t) :: s,reopened
  type(ft_chat_msg_t), allocatable :: msgs(:)
  type(hi_run_result_t) :: control
  type(hi_action_t) :: script(3)
  type(hi_budget_t) :: budget
  type(ft_status_t) :: st
  logical :: ok
  integer :: u,i,n
  character(*), parameter :: path="workbench-test.tmp"
  character(:), allocatable :: line
  allocate(msgs(0))
  call hi_build_synthetic_p17_packet(pkt)
  call turn("private-chat")
  if (s%task%revision/=0 .or. s%events(1)%who/=chat) error stop "silent team"
  call refuse("@researcher surprise")
  call refuse("/team P-17 extra")
  call turn("/team P-17")
  call turn("only-lead")
  call turn("/draft RETURN_TO_SERVICE")
  call turn("@researcher only-researcher")
  if (s%task%remaining/=2 .or. s%task%card(researcher)%verdict/="HOLD_NOT_READY") error stop "research"
  call turn("/stop")
  call refuse("@verifier continue")
  call refuse("/finish")
  call turn("/resume")
  call turn("@verifier compare original")
  call history(pkt,s,msgs)
  if (size(msgs)/=2 .or. msgs(2)%content/="compare original") error stop "new thread"
  if (index(msgs(1)%content,"HOLD ACTIVE")==0 .or. index(msgs(1)%content,"RETURN_TO_SERVICE")>0) &
    error stop "verifier used draft or missing original"
  if (.not.s%task%disputed .or. s%task%remaining/=0) error stop "wrong draft"
  call refuse("/finish")
  call turn("@verifier please approve")
  call history(pkt,s,msgs)
  if (size(msgs)/=4 .or. msgs(2)%content/="compare original") error stop "lost scoped history"
  do i=1,size(msgs)
    if (index(msgs(i)%content,"private-chat")>0 .or. index(msgs(i)%content,"only-")>0) error stop "thread leak"
  end do
  if (.not.s%task%disputed .or. s%task%board%n_entries/=4) error stop "duplicate or hidden dispute"
  line=source_line(pkt,s%task%card(verifier)%source)
  if (index(line,"WO-209@r2:L2 HOLD ACTIVE")/=1) error stop "citation"
  call turn("/stop")
  s%events(1)%reply="two"//new_line(" ")//"lines"
  call save_session(path,pkt,s,"fixture",ok)
  if (.not.ok) error stop "export"
  call save_session(path,pkt,s,"fixture",ok)
  if (ok) error stop "overwrite"
  call open_session(path,pkt,reopened,"other",ok)
  if (ok .or. reopened%count/=0) error stop "model drift"
  pkt%packet_digest(1:1)="!"
  call open_session(path,pkt,reopened,"fixture",ok)
  if (ok) error stop "source drift"
  call hi_build_synthetic_p17_packet(pkt)
  call open_session(path,pkt,reopened,"fixture",ok)
  if (.not.ok .or. reopened%count/=s%count) error stop "reopen"
  if (reopened%events(1)%reply/=s%events(1)%reply .or. .not.reopened%task%paused) error stop "multiline"
  if (report(reopened%task)/=report(s%task) .or. .not.reopened%task%disputed) error stop "lost challenge"
  open(newunit=u,file=path,access="stream",form="unformatted",status="old")
  write(u,pos=95) "!"
  close(u)
  call open_session(path,pkt,reopened,"fixture",ok)
  if (ok .or. reopened%count/=s%count) error stop "corrupt import changed live state"
  open(newunit=u,file=path,status="replace")
  write(u,'(a)') "short"
  close(u)
  call open_session(path,pkt,reopened,"fixture",ok)
  if (ok) error stop "truncated"
  open(newunit=u,file=path,status="old")
  close(u,status="delete")
  s=reopened
  call turn("/resume")
  call turn("/draft HOLD_NOT_READY")
  call refuse("/finish")
  call turn("/resolve")
  call turn("/finish")
  call refuse("/finish")
  if (.not.s%task%done .or. s%task%disputed) error stop "handoff"

  ! Same cap, one harness run with both observations and one submit.
  budget%max_steps=4
  script(1)%kind=HI_ACT_NEIGHBORS
  script(1)%arg1="P-17"
  script(2)%kind=HI_ACT_READ
  script(2)%arg1="WO-209"
  script(3)%kind=HI_ACT_SUBMIT
  script(3)%sub%verdict=""
  call hi_run_scripted_loop(pkt,"P-17","Review P-17","2026-11-15",budget,script,3,control,st)
  if (.not.ft_is_ok(st) .or. .not.control%verify%passed .or. control%n_steps/=3) error stop "control"
  if (control%submission%verdict/=s%task%draft .or. control%submission%cites(1)%doc_id/="WO-209") error stop "control result"
  print '(a)',"P-17 single 3/4, team 4/4, both HOLD_NOT_READY, wrong draft disputed"

  s=session_t()
  call turn("/team P-99")
  call turn("@verifier inspect")
  if (s%task%card(verifier)%status/="insufficient") error stop "unsupported evidence"
  call refuse("/finish")
  s=session_t()
  call turn("/team V-04")
  call turn("@verifier read")
  call turn("@researcher find")
  call turn("/draft STANDBY_CLOSED")
  call turn("/finish")
  s=session_t()
  call turn("/team P-17")
  s%task%remaining=1
  call turn("@researcher gather")
  if (.not.s%task%failed .or. s%task%remaining/=0) error stop "budget not enforced"
  call refuse("/finish")
  s=session_t()
  call refuse(" ")
  call refuse(repeat("X",max_input+1))
  call refuse(achar(27)//"[2J")
  do i=1,60
    call turn("bounded")
  end do
  call refuse("one too many")
  print '(a)',"workbench tests passed"
contains
  subroutine turn(cmd)
    character(*), intent(in) :: cmd
    call dispatch(pkt,s,cmd,ok)
    if (.not.ok) error stop "unexpected refusal "//cmd
  end subroutine
  subroutine refuse(cmd)
    character(*), intent(in) :: cmd
    n=s%count
    call dispatch(pkt,s,cmd,ok)
    if (ok .or. s%count/=n) error stop "unexpected commit "//cmd
  end subroutine
end program
