!> Portable bounded checkpoints for the local pi session. No commands or
!> filesystem references in a checkpoint are evaluated during decoding.
module ft_session_store
  use ft_kinds, only: int64
  use ft_status, only: ft_status_t, ft_status_err, ft_status_ok, ft_is_ok, FT_ERR_IO, FT_ERR_FORMAT, FT_ERR_LIMIT
  use ft_sha256, only: ft_sha256_string, ft_sha256_file
  use ft_graph, only: ft_kg_t, ft_kg_index_fortran_file, ft_kg_build_csr
  use ft_retrieval, only: ft_documents_t, ft_documents_add, ft_display_text
  use ft_agent, only: path_is_safe_relative
  implicit none
  private
  public :: ft_session_tree_t, ft_session_node_t, FT_PI_MAX_NODES, ft_pi_log_t
  public :: ft_pi_checkpoint, ft_pi_restore, ft_pi_attach, ft_pi_labels
  integer, parameter :: max_bytes=4194304, max_sources=64
  character(*), parameter :: magic="FTPI0001"
  integer, parameter :: FT_PI_MAX_NODES = 256

  type :: ft_session_node_t
    integer :: id = 0
    integer :: parent_id = 0
    character(len=:), allocatable :: branch
    character(len=:), allocatable :: role
    character(len=:), allocatable :: content
  end type ft_session_node_t

  type :: ft_session_tree_t
    integer :: n_nodes = 0
    integer :: head_id = 0
    character(len=:), allocatable :: active_branch
    type(ft_session_node_t) :: nodes(FT_PI_MAX_NODES)
  end type ft_session_tree_t

  type :: source_t
    character(:), allocatable :: path, sha
    logical :: graph=.false.
  end type

  type :: receipt_t
    character(:), allocatable :: outcome, labels, digest
    character(:), allocatable :: excerpts, review, observations
    integer :: generated=0, prompts=0, tools=0, millis=0
  end type

  type :: ft_pi_log_t
    character(:), allocatable :: model, question
    integer :: ctx=0, step_tokens=0, rounds=2, steps=3
    logical :: grounded=.false., files=.true., queued_team=.false.
    integer :: sources=0, attached=0
    type(source_t) :: refs(max_sources)
    type(receipt_t) :: receipts(FT_PI_MAX_NODES)
  end type

contains

  function ft_pi_labels(text) result(labels)
    character(*), intent(in) :: text
    character(:), allocatable :: labels
    integer :: i,j,k
    labels=""
    i=1
    do while(i<=len(text))
      j=index(text(i:),"] ")
      k=index(text(i:),new_line("a"))
      if (text(i:i)=="[" .and. j>1 .and. j<=24 .and. (k==0 .or. j<k)) labels=labels//text(i:i+j-1)
      if(k==0) exit
      i=i+k
    end do
  end function

  subroutine ft_pi_attach(log,docs,kg,path,graph,restore,st)
    type(ft_pi_log_t), intent(inout) :: log
    type(ft_documents_t), intent(inout) :: docs
    type(ft_kg_t), intent(inout) :: kg
    character(*), intent(in) :: path
    logical, intent(in) :: graph,restore
    type(ft_status_t), intent(out) :: st
    type(ft_kg_t) :: candidate
    character(64) :: before,after
    integer :: slot,ios,i,u
    integer(int64) :: bytes
    logical :: is_graph

    slot=log%attached+1
    st=ft_status_err(FT_ERR_FORMAT,"expected a relative path up to 240 bytes")
    if (.not.path_is_safe_relative(path) .or. len(path)>240 .or. ft_display_text(path)/=path) return
    is_graph=graph
    if (restore) then
      st=ft_status_err(FT_ERR_FORMAT,"use /sources and reattach the next recorded path")
      if (slot>log%sources) return
      if (path/=log%refs(slot)%path) return
      is_graph=log%refs(slot)%graph
    else
      st=ft_status_err(FT_ERR_LIMIT,"reattach or clear recorded sources before adding files")
      if (log%attached/=log%sources) return
      st=ft_status_err(FT_ERR_LIMIT,"session source limit reached")
      if (slot>max_sources) return
      do i=1,log%sources
        if (log%refs(i)%path==path .and. (is_graph.eqv.log%refs(i)%graph)) then
          st=ft_status_err(FT_ERR_FORMAT,"source already present")
          return
        end if
      end do
    end if
    if (is_graph) then
      log%files=.false.
      st=ft_status_err(FT_ERR_IO,"cannot inspect graph source")
      open(newunit=u,file=path,status="old",action="read",access="stream",form="unformatted",iostat=ios)
      if (ios/=0) return
      inquire(unit=u,size=bytes,iostat=ios)
      close(u)
      if (ios/=0) return
      st=ft_status_err(FT_ERR_LIMIT,"graph source must be 1 byte to 4 MiB")
      if (bytes<1 .or. bytes>max_bytes) return
      call ft_sha256_file(path,before,st)
      if (.not.ft_is_ok(st)) return
      if (restore) then
        if (before/=log%refs(slot)%sha) then
          st=ft_status_err(FT_ERR_FORMAT,"source changed since checkpoint")
          return
        end if
      end if
      candidate=kg
      call ft_kg_index_fortran_file(candidate,path,st)
      if (.not.ft_is_ok(st)) return
      call ft_sha256_file(path,after,st)
      if (.not.ft_is_ok(st)) return
      if (before/=after) then
        st=ft_status_err(FT_ERR_FORMAT,"graph source changed during indexing")
        return
      end if
      call ft_kg_build_csr(candidate)
      kg=candidate
    else
      if (restore) then
        call ft_documents_add(docs,path,st,log%refs(slot)%sha)
      else
        call ft_documents_add(docs,path,st)
      end if
      if (.not.ft_is_ok(st)) return
      before=docs%digests(docs%files)
    end if
    log%files=.false.
    if (.not.restore) then
      log%sources=slot
      log%refs(slot)=source_t(path,before,is_graph)
    end if
    log%attached=slot
    st=ft_status_ok()
  end subroutine

  subroutine ft_pi_checkpoint(path,tree,log,full,st)
    character(*), intent(in) :: path
    type(ft_session_tree_t), intent(in) :: tree
    type(ft_pi_log_t), intent(in) :: log
    logical, intent(in) :: full
    type(ft_status_t), intent(out) :: st
    character(:), allocatable :: buf
    character(64) :: sha
    integer :: n,u,ios,rc
    type(ft_session_tree_t), allocatable :: snapshot
    type(ft_pi_log_t), allocatable :: audit

    allocate(snapshot,source=tree)
    allocate(audit,source=log)
    allocate(character(max_bytes) :: buf)
    n=max_bytes-64
    call codec(.false.,full,buf,n,snapshot,audit,st)
    if (.not.ft_is_ok(st)) return
    call ft_sha256_string(buf(:n),sha)
    st=ft_status_err(FT_ERR_IO,"choose a new writable checkpoint path")
    open(newunit=u,file=path,status="new",action="write",form="unformatted",access="stream",iostat=ios)
    if(ios/=0) return
    write(u,iostat=ios) buf(:n),sha
    close(u,iostat=rc)
    if(ios/=0.or.rc/=0) then
      st=ft_status_err(FT_ERR_IO,"checkpoint write failed")
      return
    end if
    st=ft_status_ok()
  end subroutine

  subroutine ft_pi_restore(path,tree,log,st)
    character(*), intent(in) :: path
    type(ft_session_tree_t), intent(inout) :: tree
    type(ft_pi_log_t), intent(inout) :: log
    type(ft_status_t), intent(out) :: st
    type(ft_session_tree_t), allocatable :: candidate
    type(ft_pi_log_t), allocatable :: audit
    integer :: ios,u,n
    integer(int64) :: bytes
    character(:), allocatable :: buf
    character(64) :: sha,sha_checked

    st=ft_status_err(FT_ERR_FORMAT,"open only in a fresh session")
    if (tree%n_nodes/=0.or.log%sources/=0.or.allocated(log%question)) return
    st=ft_status_err(FT_ERR_IO,"cannot read checkpoint")
    open(newunit=u,file=path,status="old",action="read",form="unformatted",access="stream",iostat=ios)
    if (ios/=0) return
    inquire(unit=u,size=bytes,iostat=ios)
    if (ios/=0) then
      close(u)
      return
    end if
    if (bytes<72.or.bytes>max_bytes) then
      close(u)
      st=ft_status_err(FT_ERR_LIMIT,"invalid checkpoint size")
      return
    end if
    n=int(bytes)-64
    allocate(character(n) :: buf)
    read(u,iostat=ios) buf,sha
    close(u)
    if (ios/=0) return
    call ft_sha256_string(buf,sha_checked)
    st=ft_status_err(FT_ERR_FORMAT,"invalid checkpoint version or checksum")
    if (buf(:8)/=magic.or.sha/=sha_checked) return
    allocate(candidate,audit)
    call codec(.true.,.false.,buf,n,candidate,audit,st)
    if (.not.ft_is_ok(st)) return
    st=ft_status_err(FT_ERR_FORMAT,"use the same model name and context size")
    if (.not.allocated(log%model)) return
    if (log%model/=audit%model.or.log%ctx/=audit%ctx) return
    audit%step_tokens=min(audit%step_tokens,log%step_tokens)
    audit%files=.false.
    audit%attached=0
    tree=candidate
    log=audit
    st=ft_status_ok()
  end subroutine

  ! One schema for both directions. Decimal lengths count bytes. The checksum
  ! detects damage, never authorizes access, and is not a signature.
  subroutine codec(reading,full,buf,n,t,log,st)
    logical,intent(in) :: reading,full
    character(*),intent(inout) :: buf
    integer,intent(inout) :: n
    type(ft_session_tree_t),intent(inout) :: t
    type(ft_pi_log_t),intent(inout) :: log
    type(ft_status_t),intent(out) :: st
    integer :: pos,i,j
    logical :: ok,details,pending
    character(64) :: calculated

    st=ft_status_err(FT_ERR_FORMAT,"invalid or oversized session data")
    ok=.true.
    pos=9
    if (.not.reading) buf(:8)=magic
    details=full
    call flag(details)
    call field(log%model,2048)
    call number(log%ctx,1,99999999)
    call number(log%step_tokens,1,99999999)
    call number(log%rounds,1,2)
    call number(log%steps,2,3)
    call flag(log%grounded)
    call flag(log%files)
    call number(t%n_nodes,0,FT_PI_MAX_NODES)
    if (.not.ok) return
    call number(t%head_id,0,t%n_nodes)
    call field(t%active_branch,2048)
    if (.not.ok) return
    if (.not.line_ok(t%active_branch)) return
    pending=allocated(log%question)
    call flag(pending)
    if (pending) then
      call flag(log%queued_team)
      call field(log%question,2048)
      if (.not.ok) return
      if (.not.line_ok(log%question)) return
    end if
    call number(log%sources,0,max_sources)
    if (.not.ok) return
    if (log%sources>0.and.log%files) return
    do i=1,log%sources
      associate(r=>log%refs(i))
        call flag(r%graph)
        call field(r%path,240)
        call field(r%sha,64)
        if (.not.ok) return
        if (.not.path_is_safe_relative(r%path).or..not.digest_ok(r%sha)) return
        do j=1,i-1
          if (log%refs(j)%path==r%path.and.(log%refs(j)%graph.eqv.r%graph)) return
        end do
      end associate
    end do
    if (mod(t%n_nodes,2)/=0) return
    do i=1,t%n_nodes
      associate(node=>t%nodes(i))
        call number(node%id,i,i)
        call number(node%parent_id,0,i-1)
        call field(node%branch,2048)
        call field(node%role,9)
        call field(node%content,262144)
        if (.not.ok) return
        if (.not.line_ok(node%branch)) return
        if (mod(i,2)==1) then
          if (node%role/="user".or.len(node%content)>2048.or..not.line_ok(node%content)) return
          cycle
        end if
        if (node%role/="assistant".or.node%parent_id/=i-1) return
        if (node%branch/=t%nodes(node%parent_id)%branch) return
      end associate
      associate(a=>log%receipts(i))
        call field(a%outcome,16)
        call field(a%labels,1536)
        call field(a%digest,64)
        call number(a%generated,0,99999999)
        call number(a%prompts,0,99999999)
        call number(a%tools,0,6)
        call number(a%millis,0,99999999)
        if (.not.ok) return
        if (.not.digest_ok(a%digest)) return
        select case(a%outcome)
        case("answer","source-failed","unverified","reviewed","tool-failed")
          continue
        case default
          return
        end select
        if (details) then
          call field(a%excerpts,1536)
          call field(a%review,262144)
          call field(a%observations,262144)
          if (.not.ok) return
          if (len(a%excerpts)>0) then
            call ft_sha256_string(a%excerpts,calculated)
            if (calculated/=a%digest.or.ft_pi_labels(a%excerpts)/=a%labels) return
          end if
        else if (reading) then
          a%excerpts=""
          a%review=""
          a%observations=""
        end if
      end associate
    end do
    if (reading.and.pos/=n+1) return
    n=pos-1
    st=ft_status_ok()

  contains
    logical function digest_ok(s)
      character(*),intent(in) :: s
      digest_ok=len(s)==64.and.verify(s,"0123456789abcdefABCDEF")==0
    end function

    logical function line_ok(s)
      character(*),intent(in) :: s
      line_ok=len_trim(s)>0.and.index(s,new_line("a"))==0
    end function

    subroutine flag(value)
      logical,intent(inout) :: value
      integer :: k
      k=merge(1,0,value)
      call number(k,0,1)
      if (ok) value=k==1
    end subroutine

    subroutine number(value,lo,hi)
      integer,intent(inout) :: value
      integer,intent(in) :: lo,hi
      integer :: ios
      if (.not.ok) return
      ok=.false.
      if (pos+7>n) return
      if (reading) then
        if (verify(buf(pos:pos+7),"0123456789")/=0) return
        read(buf(pos:pos+7),'(i8)',iostat=ios) value
        if (ios/=0) return
      end if
      if (value<lo.or.value>hi) return
      if (.not.reading) write(buf(pos:pos+7),'(i8.8)') value
      pos=pos+8
      ok=.true.
    end subroutine

    subroutine field(value,cap)
      character(:),allocatable,intent(inout) :: value
      integer,intent(in) :: cap
      integer :: size_bytes
      if (.not.ok) return
      if (.not.reading.and..not.allocated(value)) then
        ok=.false.
        return
      end if
      size_bytes=0
      if (.not.reading) size_bytes=len(value)
      call number(size_bytes,0,cap)
      if (.not.ok) return
      ok=.false.
      if (pos+size_bytes-1>n) return
      if (reading) then
        value=buf(pos:pos+size_bytes-1)
      else
        buf(pos:pos+size_bytes-1)=value
      end if
      if (ft_display_text(value)/=value) return
      pos=pos+size_bytes
      ok=.true.
    end subroutine
  end subroutine
end module ft_session_store
