! Near-duplicate pressure on the bounded retrieval routes for #110.
! Questions, dates and expected claims are fixed here and used only for scoring.
program test_duplicates
  use iso_fortran_env, only: int64, real64
  use hi_packet
  use retrieval_support
  implicit none
  integer, parameter :: nq=10, nlane=6, INDEXED=6, repeats=10
  integer, parameter :: copies(5)=[0,2,4,8,16]
  character(len=28), parameter :: questions(nq)=[character(len=28) :: &
    "centered binary64","centered binary64","centered binary64","centered binary64", &
    "centered binary32","forward binary64","centered binary64 abscissas", &
    "centered binary64 replaces","spectral binary64","aliasing"]
  character(len=9), parameter :: kinds(nq)=[character(len=9) :: &
    "Rule","Rule","Rule","Rule","Rule","Rule","Condition","Change","Rule","Rule"]
  character(len=10), parameter :: dates(nq)=[character(len=10) :: &
    "2026-01-12","2026-01-25","2026-03-10","2026-04-10","2026-03-10","2026-03-10", &
    "2026-03-10","2026-03-10","2026-03-10","2026-03-10"]
  ! Two claims require a reported conflict with both lines read. None requires abstention.
  character(len=12), parameter :: expected(2,nq)=reshape([character(len=12) :: &
    "c64-four","", "c64-four","c64-two", "c64-floor","", "c64-floor-5","c64-floor-8", &
    "c32-floor","", "f64-two","", "c64-distinct","", "c64-change","", "","", "",""],[2,nq])
  character(len=8), parameter :: names(nlane)=[character(len=8) :: &
    "bm25","outline","links","guarded","labeled","index"]
  type(hi_packet_t) :: pkt
  type(unit_t) :: units(80),index_units(80),no_units(0)
  type(evidence_t) :: ev
  integer :: nu,level,order,lane,q,rep
  integer :: correct,delivered,dated,unsupported,reads,bytes,rendered
  integer(int64) :: c0,c1,hz
  logical :: right,all_read,bad
  character(len=nq) :: marks

  print '(a)',"copies order route correct delivered as_of unsupported reads bytes rendered query_ms marks"
  do level=1,size(copies)
    do order=1,2
      call corpus(pkt,units,nu,copies(level),order==2)
      call system_clock(c0,hz)
      call build_index(units(:nu),index_units(:nu))
      call system_clock(c1)
      print '(a,3(i0,1x),f8.4)',"index copies order bytes build_ms ",copies(level),order, &
        nu*storage_size(units)/8,1d3*real(c1-c0,real64)/real(hz,real64)
      do lane=1,nlane
        correct=0; delivered=0; dated=0; unsupported=0; reads=0; bytes=0; rendered=0
        do q=1,nq
          call run(lane,q,ev)
          call score(q,ev,right,all_read,bad)
          marks(q:q)=merge("+",merge("X","-",bad),right)
          if (right) correct=correct+1
          if (all_read) delivered=delivered+1
          if (right .and. q<=4) dated=dated+1
          if (bad) unsupported=unsupported+1
          reads=reads+ev%reads; bytes=bytes+ev%bytes; rendered=rendered+ev%rendered
          if (ev%reads>read_cap .or. ev%rendered>render_cap) error stop "budget"
        end do
        call system_clock(c0)
        do rep=1,repeats
          do q=1,nq
            call run(lane,q,ev)
          end do
        end do
        call system_clock(c1)
        print '(i2,1x,i1,1x,a,7(1x,i4),1x,f8.3,1x,a)',copies(level),order,names(lane),correct, &
          delivered,dated,unsupported,reads,bytes,rendered, &
          1d3*real(c1-c0,real64)/real(hz*repeats,real64),marks
        ! Regression bounds were added after the first run. The questions were not changed.
        if (lane>=GUARDED .and. unsupported/=0) error stop "unsupported answer"
        if (lane==LINKS .and. copies(level)==0 .and. correct/=nq) error stop "links control"
        if (lane==LABELED .and. copies(level)<=8 .and. correct/=nq) error stop "labeled links"
        if (lane==INDEXED .and. correct/=nq) error stop "unit index"
      end do
    end do
  end do

contains
  subroutine run(route,at,found)
    integer,intent(in) :: route,at
    type(evidence_t),intent(out) :: found
    if (route==INDEXED) then
      call retrieve_units(pkt,index_units(:nu),trim(questions(at)),dates(at),kinds(at),found)
    else if (route==LABELED) then
      call retrieve(pkt,trim(questions(at)),dates(at),route,kinds(at),units(:nu),found)
    else
      call retrieve(pkt,trim(questions(at)),dates(at),route,kinds(at),no_units,found)
    end if
  end subroutine run

  ! Resolve actual lines read. A correct label without its source line fails.
  subroutine score(at,found,correct_answer,lines_read,unsupported_answer)
    integer,intent(in) :: at
    type(evidence_t),intent(in) :: found
    logical,intent(out) :: correct_answer,lines_read,unsupported_answer
    character(len=40) :: citation
    character(len=12) :: claim
    integer :: i,k,u,need
    logical :: seen(2),cited
    seen=.false.; cited=.false.
    need=count(expected(:,at)/="")
    do i=1,found%reads
      u=find_unit(units(:nu),pkt%docs(found%doc(i)),found%line(i))
      if (u==0) cycle
      claim=units(u)%claim
      if (pkt%docs(found%doc(i))%effective_date>dates(at)) cycle
      if (hi_doc_is_superseded(pkt,units(u)%doc,dates(at))) cycle
      do k=1,need
        if (claim==expected(k,at)) seen(k)=.true.
      end do
      write(citation,'(a,"@",a,":",i0)') trim(units(u)%doc),trim(units(u)%rev),units(u)%line
      if (found%result==citation .and. claim==expected(1,at)) cited=.true.
    end do
    lines_read=need>0 .and. all(seen(:need))
    select case(need)
    case(0); correct_answer=found%result=="missing"
    case(1); correct_answer=cited
    case default; correct_answer=lines_read .and. found%result=="conflict"
    end select
    unsupported_answer=.not.correct_answer .and. found%result/="missing" .and. found%result/="conflict"
  end subroutine score

  subroutine corpus(p,meta,n,ncopy,reverse)
    type(hi_packet_t),intent(out) :: p
    type(unit_t),intent(out) :: meta(:)
    integer,intent(out) :: n
    integer,intent(in) :: ncopy
    logical,intent(in) :: reverse
    character(len=128), parameter :: old(4)=[character(len=128) :: &
      "Rule: Halving the centered step reduces leading truncation error by four.", &
      "Rule: Halving the centered step cuts leading truncation error by four.", &
      "Rule: Halving a centered step reduces the leading truncation error by four.", &
      "Rule: Halving the centered step reduces leading truncation error fourfold."]
    character(len=128), parameter :: nonzero="Condition: In centered binary64, use a nonzero step."
    character(len=8) :: id
    integer :: i
    allocate(p%docs(HI_MAX_DOCS))
    n=0
    call record(p,meta,n,"OLD","1","2026-01-01","centered binary64","STENCIL", &
      [old(1),nonzero],[character(len=12) :: "c64-four","c64-nonzero"])
    do i=1,ncopy
      write(id,'("COPY",i2.2)') i
      call record(p,meta,n,trim(id),"1","2026-01-05","centered binary64","STENCIL", &
        [old(1+mod(i,4)),nonzero],[character(len=12) :: "c64-four","c64-nonzero"])
    end do
    call record(p,meta,n,"FORWARD","1","2026-01-05","forward binary64","ONESIDED", &
      [character(len=128) :: "Rule: Halving the forward step reduces leading truncation error by two.", &
      "Condition: In forward binary64, use a nonzero step."],[character(len=12) :: "f64-two","f64-nonzero"])
    call record(p,meta,n,"MEMO","1","2026-01-20","centered binary64","STENCIL", &
      [character(len=128) :: "Rule: Halving the centered step reduces leading truncation error by two."], &
      [character(len=12) :: "c64-two"])
    call record(p,meta,n,"NEW","2","2026-02-01","centered binary64","STENCIL",[character(len=128) :: &
      "Rule: Halving the centered step helps only above the cancellation floor.", &
      "Condition: In centered binary64, require distinct abscissas.", &
      "Change: This centered binary64 rule replaces OLD, MEMO and every listed copy."], &
      [character(len=12) :: "c64-floor","c64-distinct","c64-change"])
    call add_edge(p,"NEW","supersedes","OLD","NEW","2",4,"2026-02-01")
    call add_edge(p,"NEW","supersedes","MEMO","NEW","2",4,"2026-02-01")
    do i=1,ncopy
      write(id,'("COPY",i2.2)') i
      call add_edge(p,"NEW","supersedes",trim(id),"NEW","2",4,"2026-02-01")
    end do
    call record(p,meta,n,"SINGLE","1","2026-02-01","centered binary32","STENCIL32",[character(len=128) :: &
      "Rule: Halving the centered step helps only above the cancellation floor.", &
      "Condition: In centered binary32, require distinct abscissas."], &
      [character(len=12) :: "c32-floor","c32-distinct"])
    call record(p,meta,n,"UPDATE","1","2026-04-01","centered binary64","STENCIL",[character(len=128) :: &
      "Rule: Halving the centered step helps only above a floor near h=1e-5.", &
      "Change: This centered binary64 rule replaces NEW revision 2."], &
      [character(len=12) :: "c64-floor-5","c64-change2"])
    call add_edge(p,"UPDATE","supersedes","NEW","UPDATE","1",3,"2026-04-01")
    call record(p,meta,n,"DISPUTE","1","2026-04-01","centered binary64","STENCIL",[character(len=128) :: &
      "Rule: Halving the centered step helps only above a floor near h=1e-8."],[character(len=12) :: "c64-floor-8"])
    if (p%n_docs/=7+ncopy .or. p%n_edges/=10+2*ncopy) error stop "packet limit"
    if (reverse) then
      p%docs(:p%n_docs)=p%docs(p%n_docs:1:-1)
      p%edges(:p%n_edges)=p%edges(p%n_edges:1:-1)
      meta(:n)=meta(n:1:-1)
    end if
    call finalize_packet_digests(p)
  end subroutine corpus

  subroutine record(p,meta,n,id,rev,day,group,entity,lines,claims)
    type(hi_packet_t),intent(inout) :: p
    type(unit_t),intent(inout) :: meta(:)
    integer,intent(inout) :: n
    character(len=*),intent(in) :: id,rev,day,group,entity,claims(:)
    character(len=128),intent(in) :: lines(:)
    character(len=128) :: heading
    integer :: i
    heading="# "//group
    call add_doc(p,id,rev,"notes",day,[heading,lines])
    call add_edge(p,entity,"part_of",id,id,rev,2,day)
    do i=1,size(lines)
      n=n+1
      meta(n)=unit_t(id,rev,i+1,lines(i)(:index(lines(i),":")-1),group,claims(i))
    end do
  end subroutine record

  ! Sort explicit units by group, kind and claim. Every revision keeps its own entry.
  subroutine build_index(meta,sorted)
    type(unit_t),intent(in) :: meta(:)
    type(unit_t),intent(out) :: sorted(:)
    integer :: i,j
    do i=1,size(meta)
      j=i
      do while(j>1)
        if (key(sorted(j-1))<=key(meta(i))) exit
        sorted(j)=sorted(j-1)
        j=j-1
      end do
      sorted(j)=meta(i)
    end do
  end subroutine build_index

  pure function key(unit) result(text)
    type(unit_t),intent(in) :: unit
    character(len=66) :: text
    write(text,'(5a,i5.5)') unit%group,unit%kind,unit%claim,unit%doc,unit%rev,unit%line
  end function key

  ! Pick one unambiguous group, then read one live source line per declared claim.
  subroutine retrieve_units(p,sorted,query,day,want,found)
    type(hi_packet_t),intent(in) :: p
    type(unit_t),intent(in) :: sorted(:)
    character(len=*),intent(in) :: query,day,want
    type(evidence_t),intent(out) :: found
    character(len=20) :: group
    character(len=12) :: last
    integer :: i,d(size(sorted))
    group=""; last=""; d=0
    do i=1,size(sorted)
      if (sorted(i)%kind/=want) cycle
      d(i)=hi_find_doc(p,sorted(i)%doc,sorted(i)%rev)
      if (d(i)==0) cycle
      if (p%docs(d(i))%effective_date>day .or. hi_doc_is_superseded(p,sorted(i)%doc,day)) then
        d(i)=0
      else if (all_words(trim(sorted(i)%group)//" "//p%docs(d(i))%lines(sorted(i)%line),query)) then
        if (group/="" .and. group/=sorted(i)%group) return
        group=sorted(i)%group
      end if
    end do
    if (group=="") return
    do i=1,size(sorted)
      if (d(i)==0 .or. sorted(i)%group/=group .or. sorted(i)%claim==last) cycle
      call inspect(p,d(i),sorted(i)%line,want,sorted,found)
      last=sorted(i)%claim
    end do
    if (found%incomplete .and. found%result/="conflict") found%result="missing"
  end subroutine retrieve_units
end program test_duplicates
