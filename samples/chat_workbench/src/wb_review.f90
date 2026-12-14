! One explicit, read-only review. The harness owns every source action.
module wb_review
  use fortransformer, only: ft_blackboard_t, ft_bb_post, ft_is_ok, ft_status_t, ft_sha256_string
  use hi_packet, only: hi_packet_t, hi_read_lines, hi_graph_neighbors, hi_neighbor_hit_t, HI_MAX_HITS, HI_REL_BLOCKS
  use hi_harness, only: hi_budget_t, hi_action_t, hi_run_result_t, hi_citation_t, hi_run_scripted_loop, &
                        HI_ACT_READ, HI_ACT_NEIGHBORS, HI_ACT_SUBMIT, HI_ACT_ABSTAIN, HI_EXIT_BUDGET
  implicit none
  private
  integer, parameter, public :: chat=1, lead=2, researcher=3, verifier=4
  character(10), parameter, public :: names(4)=[character(10):: "chat","lead","researcher","verifier"]
  character(*), parameter :: asof="2026-11-15"
  type, public :: finding_t
    integer :: revision=0, remaining=0, owner=0
    character(32) :: verdict="", status="waiting on evidence"
    type(hi_citation_t) :: source
    character(64) :: receipt=""
  end type
  type, public :: review_t
    integer :: revision=0, remaining=4, owner=lead, prompt_left=2048
    character(8) :: target=""
    character(32) :: draft=""
    logical :: paused=.false., disputed=.false., done=.false., failed=.false.
    type(finding_t) :: card(researcher:verifier)
    type(ft_blackboard_t) :: board
  end type
  public :: inspect_sources, review_status, revise, finish, cite, source_line, number
contains
  function number(i) result(s)
    integer, intent(in) :: i
    character(:), allocatable :: s
    character(20) :: tmp
    write(tmp,'(i0)') i
    s=trim(tmp)
  end function

  function cite(c) result(s)
    type(hi_citation_t), intent(in) :: c
    character(:), allocatable :: s
    s=""
    if (c%doc_id/="") s=trim(c%doc_id)//"@"//trim(c%rev)//" L"//number(c%line_start)
  end function

  function source_line(pkt,c) result(s)
    type(hi_packet_t), intent(in) :: pkt
    type(hi_citation_t), intent(in) :: c
    character(:), allocatable :: s, line
    character(16) :: rev
    type(ft_status_t) :: st
    s="No verified source. Ask a specialist first."
    if (c%doc_id=="") return
    call hi_read_lines(pkt,c%doc_id,c%line_start,c%line_end,line,rev,st)
    if (.not.ft_is_ok(st)) return
    if (rev==c%rev .and. index(line,trim(c%quote))>0) s=trim(line)
  end function

  function review_status(t) result(s)
    type(review_t), intent(in) :: t
    character(:), allocatable :: s
    if (t%revision==0) then
      s="chat | no sources | /team P-17 starts a review"
      return
    else if (t%done) then
      s="done | advisory only"
    else if (t%paused) then
      s="stopped | /resume"
    else if (t%failed) then
      s="stopped | failed handoff or budget exhausted"
    else if (t%disputed) then
      s="needs a decision | dispute | /show then /resolve"
      if (t%card(researcher)%revision==0) s="dispute | waiting on evidence | ask @researcher"
    else if (any(t%card%revision==0)) then
      s="waiting on evidence | ask @researcher and @verifier"
    else if (any(t%card%status=="insufficient")) then
      s="waiting on evidence | insufficient sources"
    else if (t%draft=="") then
      s="running | /draft VERDICT"
    else
      s="needs a decision | /finish"
    end if
    s="lead r"//number(t%revision)//" | synthetic "//trim(t%target)//" | "//s//" | "// &
      number(t%remaining)//" actions left | draft "//trim(t%draft)
    if (t%disputed .and. index(s,"dispute")==0) s=s//" | dispute"
  end function

  subroutine assess(t)
    type(review_t), intent(inout) :: t
    associate(v=>t%card(verifier),r=>t%card(researcher))
      if (v%revision==0 .or. v%status=="insufficient") return
      if (t%draft=="" .and. r%revision==0) return
      if ((t%draft/="" .and. v%verdict/=t%draft) .or. (r%revision>0 .and. r%verdict/=v%verdict)) then
        t%disputed=.true.
        v%status="dispute"
      else if (.not.t%disputed) then
        v%status="agree"
      end if
    end associate
  end subroutine

  subroutine revise(t,draft,resolve,ok)
    type(review_t), intent(inout) :: t
    character(*), intent(in) :: draft
    logical, intent(in) :: resolve
    logical, intent(out) :: ok
    ok=.false.
    if (t%revision==0 .or. t%done .or. t%paused .or. t%failed) return
    if (resolve) then
      if (.not.t%disputed .or. any(t%card%revision==0)) return
      if (t%card(verifier)%source%doc_id=="" .or. t%card(verifier)%verdict/=t%card(researcher)%verdict) return
      t%disputed=.false.
      t%draft=t%card(verifier)%verdict
    else
      select case(draft)
      case("HOLD_NOT_READY","RETURN_TO_SERVICE","STANDBY_CLOSED")
        if (t%draft==draft) return
        t%draft=draft
      case default
        return
      end select
    end if
    t%revision=t%revision+1
    call ft_bb_post(t%board,t%revision,"lead","draft",trim(t%draft))
    call assess(t)
    ok=.true.
  end subroutine

  subroutine finish(t,ok)
    type(review_t), intent(inout) :: t
    logical, intent(out) :: ok
    ok=.false.
    if (t%done .or. t%paused .or. t%disputed .or. t%failed .or. t%draft=="") return
    if (t%card(verifier)%status/="agree" .or. any(t%card%verdict/=t%draft)) return
    if (any(t%card%revision==0)) return
    t%done=.true.
    call ft_bb_post(t%board,t%revision,"lead","final",trim(t%draft))
    ok=.true.
  end subroutine

  ! Neither draft nor specialist text enters source selection. The verifier
  ! reads a full original even when the researcher used just an edge.
  subroutine inspect_sources(pkt,t,who)
    type(hi_packet_t), intent(in) :: pkt
    type(review_t), intent(inout) :: t
    integer, intent(in) :: who
    type(hi_neighbor_hit_t) :: neighbors(HI_MAX_HITS)
    type(hi_run_result_t) :: run
    type(hi_budget_t) :: budget
    type(hi_action_t) :: a(2)
    type(ft_status_t) :: st
    integer :: i,n,e
    character(:), allocatable :: receipt
    if (who<researcher .or. who>verifier .or. t%revision==0) return
    if (t%paused .or. t%done .or. t%failed .or. t%card(who)%revision>0) return
    budget%max_steps=t%remaining
    budget%max_prompt_tokens=t%prompt_left
    if (budget%max_steps<1) then
      t%failed=.true.
      return
    end if
    a(1)%kind=HI_ACT_NEIGHBORS
    a(1)%arg1=t%target
    a(2)%kind=HI_ACT_SUBMIT
    a(2)%sub%verdict=""
    if (t%target=="V-04") then
      a(1)%kind=HI_ACT_READ
      a(1)%arg1="MAN-V04"
    else if (t%target=="P-99") then
      a(2)%kind=HI_ACT_ABSTAIN
    else if (who==verifier) then
      call hi_graph_neighbors(pkt,t%target,2,asof,neighbors,n)
      a(1)%kind=HI_ACT_READ
      a(1)%arg1=""
      do i=1,n
        e=neighbors(i)%edge_idx
        if (pkt%edges(e)%rel_type/=HI_REL_BLOCKS .or. neighbors(i)%superseded) cycle
        a(1)%arg1=pkt%edges(e)%evidence_doc
        exit
      end do
    end if
    call hi_run_scripted_loop(pkt,t%target,"Review "//trim(t%target),asof,budget,a,2,run,st)
    t%remaining=t%remaining-run%n_steps
    t%prompt_left=t%prompt_left-run%total_prompt_tokens
    if (.not.ft_is_ok(st) .or. run%exit_code==HI_EXIT_BUDGET .or. run%n_invalid_actions>0 .or. &
        .not.run%verify%passed .or. run%n_steps/=2) then
      t%failed=.true.
      return
    end if
    receipt=run%contract_sha256//run%goal_sha256//trim(run%as_of_date)
    do i=1,run%n_steps
      receipt=receipt//run%steps(i)%obs_digest//number(run%steps(i)%prompt_tokens)//"/"//number(run%steps(i)%action_kind)
    end do
    associate(c=>t%card(who))
      c%owner=who
      c%revision=t%revision
      c%remaining=t%remaining
      c%verdict=run%submission%verdict
      c%source=run%submission%cites(1)
      c%status=merge("insufficient","reported    ",run%submission%n_cites==0)
      call ft_sha256_string(receipt//c%verdict//cite(c%source),c%receipt)
      call ft_bb_post(t%board,c%revision,names(who),"finding",trim(c%verdict)//" "//cite(c%source),run%n_steps)
    end associate
    call assess(t)
  end subroutine
end module
