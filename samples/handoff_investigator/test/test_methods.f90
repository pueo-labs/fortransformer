! Frozen retrieval ablation for #67. The oracle is consulted only for scoring.
program test_methods
  use iso_fortran_env, only: int64, real64
  use hi_methods, only: slope
  use hi_packet
  implicit none
  integer, parameter :: nq=9, cap=4
  character(len=32), parameter :: questions(nq)=[character(len=32) :: &
    "gradient", "gradient", "gradient", "slope", "curvature", "quadrature", "obsolete", "absent", "halving"]
  character(len=10), parameter :: dates(nq)=[character(len=10) :: &
    "2026-01-10","2026-03-10","2026-04-10",&
    "2026-03-10","2026-03-10","2026-03-10","2026-03-10","2026-03-10","2026-03-10"]
  character(len=40), parameter :: oracle(nq)=[character(len=40) :: &
    "OLD@1:2","NEW@2:2","conflict","NEW@2:2","BOOK@1:6","BOOK@1:3","missing","missing","NEW@2:2"]
  type(hi_packet_t) :: pkt
  character(len=10), parameter :: imported(2)=["2026-05-10","2026-06-12"]
  character(len=40) :: found, first(nq,3)
  integer :: order, lane, q, bytes, used, total, correct, abstain, reads, nread
  integer(int64) :: c0,c1,c2,hz
  real(real64) :: err1,err2

  ! First check the method, including the representability limit in the update.
  err1 = abs(slope(1d0,0.01d0)-cos(1d0))
  err2 = abs(slope(1d0,0.005d0)-cos(1d0))
  if (abs(err1/err2-4d0)>1d-4 .or. abs(slope(1d0,2d0**(-56)))>0) error stop "method control"
  do order=1,2
    call system_clock(c0,hz)
    call corpus(pkt,order==2)
    call system_clock(c1)
    print '(a,a,i0,a,f9.3)',imported(order)," import order ",order," build ms ",1d3*(c1-c0)/hz
    do lane=1,3
      correct=0; abstain=0; total=0; reads=0
      call system_clock(c1)
      do q=1,nq
        call retrieve(pkt,questions(q),dates(q),lane,found,bytes,nread)
        if (order==1) first(q,lane)=found
        if (found/=first(q,lane)) error stop "import order changed citation"
        if (found==oracle(q)) correct=correct+1
        if (found==oracle(q) .and. (found=="missing".or.found=="conflict")) abstain=abstain+1
        total=total+bytes
        reads=reads+nread
      end do
      call system_clock(c2)
      used=(total+3)/4
      print '(a,6(i0,1x),a,f10.3)', "lane correct abstentions reads bytes est_tokens ", &
        lane,correct,abstain,reads,total,used," query ms ",1d3*(c2-c1)/hz
      print '(9(a,1x))', (trim(first(q,lane)),q=1,nq)
      if (first(6,lane)/="BOOK@1:3" .or. first(7,lane)/="missing" .or. first(8,lane)/="missing") &
        error stop "lexical or abstention control"
      if (lane>=2 .and. first(5,lane)/="BOOK@1:6") error stop "bad local reference"
      if (lane==3 .and. correct/=nq) error stop "graph + outline citation regression"
    end do
  end do

contains
  subroutine corpus(p,reverse)
    type(hi_packet_t),intent(out) :: p
    logical,intent(in) :: reverse
    character(len=HI_LINE_LEN) :: source(HI_MAX_LINES)
    integer :: u,ios,n
    allocate(p%docs(HI_MAX_DOCS))
    open(newunit=u,file="src/hi_methods.f90",status="old",action="read")
    n=0
    do while(n<HI_MAX_LINES)
      read(u,'(a)',iostat=ios) source(n+1)
      if (is_iostat_end(ios)) exit
      if (ios/=0) error stop "read module"
      n=n+1
    end do
    close(u)
    call add_doc(p,"CODE","1","fortran","2026-01-01",source(:n))
    call add_doc(p,"OLD","1","notes","2026-01-01",[character(len=128) :: &
      "# Convergence","Rule: Halving the step reduces leading truncation error by four."])
    call add_doc(p,"NEW","2","notes","2026-02-01",[character(len=128) :: &
      "# Convergence","Rule: Halving helps only above the cancellation floor. Require distinct abscissas.", &
      "Replaces OLD revision 1."])
    call add_doc(p,"UPDATE","1","notes","2026-04-01",[character(len=128) :: &
      "# Convergence","Rule: Distinct representable points are still required.","Replaces NEW revision 2."])
    call add_doc(p,"DISPUTE","1","notes","2026-04-01",[character(len=128) :: &
      "# Convergence","Rule: Halving always improves the answer, including at rounded coincident points."])
    call add_doc(p,"BOOK","1","notes","2026-01-01",[character(len=128) :: &
      "# Methods","## Limits","Rule: Quadrature requires a finite interval.", &
      "## Limits","Curvature see BOOK@1:6","Rule: Use a twice differentiable function.", &
      "Obsolete see BOOK@0:6"])
    call add_edge(p,"CODE","part_of","STENCIL","CODE","1",5,"2026-01-01")
    call add_edge(p,"STENCIL","part_of","OLD","OLD","1",2,"2026-01-01")
    call add_edge(p,"STENCIL","part_of","NEW","NEW","2",2,"2026-02-01")
    call add_edge(p,"NEW","supersedes","OLD","NEW","2",3,"2026-02-01")
    call add_edge(p,"UPDATE","supersedes","NEW","UPDATE","1",3,"2026-04-01")
    call add_edge(p,"STENCIL","part_of","UPDATE","UPDATE","1",2,"2026-04-01")
    call add_edge(p,"STENCIL","part_of","DISPUTE","DISPUTE","1",2,"2026-04-01")
    if (reverse) then
      p%docs(:p%n_docs)=p%docs(p%n_docs:1:-1)
      p%edges(:p%n_edges)=p%edges(p%n_edges:1:-1)
    end if
    call finalize_packet_digests(p)
  end subroutine corpus

  subroutine retrieve(p,query,day,mode,result,byte_count,read_count)
    type(hi_packet_t),intent(in) :: p
    character(len=*),intent(in) :: query,day
    integer,intent(in) :: mode
    character(len=*),intent(out) :: result
    integer,intent(out) :: byte_count,read_count
    type(hi_search_hit_t) :: hits(HI_MAX_HITS)
    type(hi_neighbor_hit_t) :: nbr(HI_MAX_HITS)
    integer :: nh,i,j,d,l,k,nn,e,r,ref,level
    character(len=HI_LINE_LEN) :: line
    character(len=64) :: path,child
    character(len=180) :: heading(HI_MAX_LINES)
    character(len=40) :: citation
    integer :: spans(HI_MAX_LINES),starts(HI_MAX_LINES)

    result="missing"; byte_count=0; read_count=0
    call hi_bm25_search(p,trim(query),day,cap,hits,nh)
    do i=1,nh
      if (hits(i)%is_superseded) cycle
      d=hits(i)%doc_idx
      l=hits(i)%line_start
      call inspect(p,d,l,result,byte_count,read_count)
      if (mode==1) cycle
      ! Keep parent, child, and starting line. Duplicate headings are distinct.
      path=""; child=""; level=1
      do j=1,p%docs(d)%n_lines
        line=p%docs(d)%lines(j)
        if (index(line,"# ")==1) then
          path=line(3:); child=""; level=j
        else if (index(line,"## ")==1) then
          child=line(4:); level=j
        end if
        starts(j)=level
        spans(level:j)=j
        heading(j)=trim(p%docs(d)%doc_id)//"@"//trim(p%docs(d)%rev)//"/"//trim(path)//"/"//trim(child)
      end do
      line=p%docs(d)%lines(l)
      k=index(line," see ")
      if (k>0) then
        ! Resolve an exact immutable reference only. Never guess a revision.
        do ref=1,p%docs(d)%n_lines
          write(citation,'(a,"@",a,":",i0)') trim(p%docs(d)%doc_id),trim(p%docs(d)%rev),ref
          if (line(k+5:)==citation) call inspect(p,d,ref,result,byte_count,read_count)
        end do
      else if (starts(l)==l .and. spans(l)>l .and. hi_contains_ci(heading(l),trim(query))) then
        call inspect(p,d,l+1,result,byte_count,read_count)
      end if
      if (mode==3) then
        call hi_graph_neighbors(p,p%docs(d)%doc_id,2,day,nbr,nn)
        do r=1,nn
          e=nbr(r)%edge_idx
          if (nbr(r)%superseded .or. p%edges(e)%rel_type==HI_REL_SUPERSEDES) cycle
          j=hi_find_doc(p,p%edges(e)%evidence_doc,p%edges(e)%evidence_rev)
          if (j==d .or. j<=0) cycle
          call inspect(p,j,p%edges(e)%evidence_line,result,byte_count,read_count)
        end do
      end if
      exit
    end do
  end subroutine retrieve

  subroutine inspect(p,d,l,result,byte_count,read_count)
    type(hi_packet_t),intent(in) :: p
    integer,intent(in) :: d,l
    character(len=*),intent(inout) :: result
    integer,intent(inout) :: byte_count,read_count
    character(len=40) :: citation
    if (read_count>=cap .or. l<1 .or. l>p%docs(d)%n_lines) return
    read_count=read_count+1
    byte_count=byte_count+len_trim(p%docs(d)%lines(l))
    if (index(p%docs(d)%lines(l),"Rule: ")/=1) return
    write(citation,'(a,"@",a,":",i0)') trim(p%docs(d)%doc_id),trim(p%docs(d)%rev),l
    if (result=="missing") then
      result=citation
    else if (result/=citation) then
      result="conflict"
    end if
  end subroutine inspect
end program test_methods
