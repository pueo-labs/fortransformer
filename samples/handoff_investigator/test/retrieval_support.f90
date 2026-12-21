! Bounded retrieval shared by the methods and near-duplicate ablations.
module retrieval_support
  use hi_packet
  implicit none
  private
  integer, parameter, public :: read_cap=4, render_cap=512
  integer, parameter, public :: BM25=1, OUTLINE=2, LINKS=3, GUARDED=4, LABELED=5

  ! Explicit fixture metadata for one source line. Labels are never citations.
  type, public :: unit_t
    character(len=16) :: doc=""
    character(len=4) :: rev=""
    integer :: line=0
    character(len=9) :: kind=""
    character(len=20) :: group=""
    character(len=12) :: claim=""
  end type unit_t

  type, public :: evidence_t
    character(len=40) :: result="missing"
    character(len=12) :: claim=""
    integer :: reads=0, bytes=0, rendered=0
    integer :: doc(read_cap)=0, line(read_cap)=0
    logical :: incomplete=.false.
  end type evidence_t

  public :: retrieve, inspect, find_unit, all_words

contains
  ! BM25, OUTLINE and LINKS are the routes from #67. GUARDED uses the same packet
  ! calls with full candidate lists, one hop per call, a whole-query check and
  ! abstention when evidence was left out. LABELED also skips declared repeats.
  subroutine retrieve(p,query,day,mode,want,units,ev)
    type(hi_packet_t),intent(in) :: p
    character(len=*),intent(in) :: query,day,want
    integer,intent(in) :: mode
    type(unit_t),intent(in) :: units(:)
    type(evidence_t),intent(out) :: ev
    type(hi_search_hit_t) :: hits(HI_MAX_HITS)
    type(hi_neighbor_hit_t) :: near(HI_MAX_HITS),nbr(HI_MAX_HITS)
    integer :: nh,i,j,d,l,k,nn,e,r,ref,level,m
    character(len=HI_LINE_LEN) :: line
    character(len=64) :: path,child
    character(len=180) :: heading(HI_MAX_LINES)
    character(len=40) :: citation
    character(len=32) :: entity
    integer :: spans(HI_MAX_LINES),starts(HI_MAX_LINES)

    call hi_bm25_search(p,trim(query),day,merge(HI_MAX_HITS,read_cap,mode>=GUARDED),hits,nh)
    do i=1,nh
      if (hits(i)%is_superseded) cycle
      d=hits(i)%doc_idx
      l=hits(i)%line_start
      if (mode>=GUARDED) then
        if (.not.covers(p%docs(d),query)) cycle
      end if
      call inspect(p,d,l,want,units,ev)
      if (mode==BM25) cycle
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
          if (line(k+5:)==citation) call inspect(p,d,ref,want,units,ev)
        end do
      else if (starts(l)==l .and. spans(l)>l .and. hi_contains_ci(heading(l),trim(query))) then
        call inspect(p,d,l+1,want,units,ev)
      end if
      if (mode==LINKS) then
        call hi_graph_neighbors(p,p%docs(d)%doc_id,2,day,nbr,nn)
        call follow()
      else if (mode>=GUARDED) then
        ! Hopping separately keeps retirement links out of the topic's list.
        call hi_graph_neighbors(p,p%docs(d)%doc_id,1,day,near,m)
        ev%incomplete=ev%incomplete .or. m==HI_MAX_HITS
        do j=1,m
          e=near(j)%edge_idx
          if (p%edges(e)%rel_type/=HI_REL_PART_OF) cycle
          entity=p%edges(e)%src_entity
          if (entity==p%docs(d)%doc_id) entity=p%edges(e)%dst_entity
          call hi_graph_neighbors(p,trim(entity),1,day,nbr,nn)
          ev%incomplete=ev%incomplete .or. nn==HI_MAX_HITS
          call follow()
        end do
      end if
      exit
    end do
    if (mode>=GUARDED .and. ev%incomplete .and. ev%result/="conflict") ev%result="missing"

  contains
    subroutine follow()
      integer :: at,u
      do r=1,nn
        e=nbr(r)%edge_idx
        if (nbr(r)%superseded .or. p%edges(e)%rel_type==HI_REL_SUPERSEDES) cycle
        at=hi_find_doc(p,p%edges(e)%evidence_doc,p%edges(e)%evidence_rev)
        if (at==d .or. at<=0) cycle
        if (mode==LABELED) then
          u=find_unit(units,p%docs(at),p%edges(e)%evidence_line)
          if (u>0) then
            if (units(u)%kind/=want .or. units(u)%claim==ev%claim) cycle
          end if
        end if
        call inspect(p,at,p%edges(e)%evidence_line,want,units,ev)
      end do
    end subroutine follow
  end subroutine retrieve

  ! One source-line read. Distinct citations conflict unless explicit metadata
  ! says that both lines make the same claim. Similar text is never enough.
  subroutine inspect(p,d,l,want,units,ev)
    type(hi_packet_t),intent(in) :: p
    integer,intent(in) :: d,l
    character(len=*),intent(in) :: want
    type(unit_t),intent(in) :: units(:)
    type(evidence_t),intent(inout) :: ev
    character(len=40) :: citation
    character(len=12) :: claim
    integer :: width,u
    if (l<1 .or. l>p%docs(d)%n_lines) return
    write(citation,'(a,"@",a,":",i0)') trim(p%docs(d)%doc_id),trim(p%docs(d)%rev),l
    width=len_trim(citation)+1+len_trim(p%docs(d)%lines(l))+1
    if (ev%reads>=read_cap .or. ev%rendered+width>render_cap) then
      ev%incomplete=.true.
      return
    end if
    ev%reads=ev%reads+1
    ev%doc(ev%reads)=d
    ev%line(ev%reads)=l
    ev%bytes=ev%bytes+len_trim(p%docs(d)%lines(l))
    ev%rendered=ev%rendered+width
    if (index(p%docs(d)%lines(l),trim(want)//": ")/=1) return
    claim=""
    u=find_unit(units,p%docs(d),l)
    if (u>0) claim=units(u)%claim
    if (ev%result=="missing") then
      ev%result=citation
      ev%claim=claim
    else if (ev%result/=citation .and. (claim=="" .or. claim/=ev%claim)) then
      ev%result="conflict"
    end if
  end subroutine inspect

  pure integer function find_unit(units,doc,line) result(at)
    type(unit_t),intent(in) :: units(:)
    type(hi_doc_t),intent(in) :: doc
    integer,intent(in) :: line
    do at=1,size(units)
      if (units(at)%doc==doc%doc_id .and. units(at)%rev==doc%rev .and. units(at)%line==line) return
    end do
    at=0
  end function find_unit

  pure logical function covers(doc,query)
    type(hi_doc_t),intent(in) :: doc
    character(len=*),intent(in) :: query
    character(len=HI_LINE_LEN*HI_MAX_LINES) :: text
    integer :: i
    text=""
    do i=1,doc%n_lines
      text((i-1)*HI_LINE_LEN+1:i*HI_LINE_LEN)=doc%lines(i)
    end do
    covers=all_words(text,query)
  end function covers

  pure logical function all_words(text,query) result(found)
    character(len=*),intent(in) :: text,query
    integer :: at,next
    found=len_trim(query)>0
    at=1
    do while(found .and. at<=len_trim(query))
      next=index(query(at:)//" "," ")
      if (next>1) found=hi_contains_ci(text,query(at:at+next-2))
      at=at+next
    end do
  end function all_words
end module retrieval_support
