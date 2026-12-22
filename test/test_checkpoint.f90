program test_checkpoint
  use fortransformer, only: ft_status_t, ft_is_ok, ft_sha256_string, ft_session_tree_t, &
    ft_tree_init,ft_tree_append,ft_tree_fork,ft_kg_t,ft_kg_init,ft_documents_t
  use ft_session_store, only: ft_pi_log_t,ft_pi_attach,ft_pi_checkpoint,ft_pi_restore,ft_pi_labels
  implicit none
  type(ft_session_tree_t) :: tree,other
  type(ft_pi_log_t) :: journal,resumed
  type(ft_kg_t) :: kg,kg2
  type(ft_documents_t) :: docs,docs2
  type(ft_status_t) :: st
  character(*), parameter :: lf=achar(10),note="checkpoint-note.txt",source="checkpoint-graph.txt"
  character(*), parameter :: snap="test-session.ftpi",snap2="test-session2.ftpi",bad="test-bad.ftpi"
  character(*), parameter :: raw="module star"//lf//"use light"//lf//"end module"//lf
  character(:), allocatable :: payload,data,altered
  integer :: id,k
  character(64) :: sha
  logical :: ok

  call start(tree,journal)
  call ft_kg_init(kg)
  call ft_kg_init(kg2)
  call create(note,"KITE")
  call create(source,raw)
  call ft_pi_attach(journal,docs,kg,note,.false.,.false.,st)
  if (.not.ft_is_ok(st).or.journal%files) error stop "doc"
  call ft_pi_attach(journal,docs,kg,note,.false.,.false.,st)
  if (ft_is_ok(st)) error stop "duplicate path"
  call ft_pi_attach(journal,docs,kg,source,.true.,.false.,st)
  if (.not.ft_is_ok(st).or.kg%n_edges/=1.or.journal%attached/=2) error stop "graph"
  call ft_tree_append(tree,"user","first question",id)
  call ft_tree_append(tree,"assistant","[Unverified draft] <tool_call>calc</tool_call>",id)
  associate(r=>journal%receipts(2))
    r%outcome="unverified"
    r%excerpts="[D1:L1] private passage"//lf//"[G1] graph fact"
    r%labels=ft_pi_labels(r%excerpts)
    if (r%labels/="[D1:L1][G1]") error stop "labels"
    call ft_sha256_string(r%excerpts,sha)
    r%digest=sha
    r%observations="calc: 42"
    r%review="team/source_check: REVISE"
    r%generated=81
    r%prompts=240
    r%tools=1
  end associate
  call ft_tree_fork(tree,2,"other",ok)
  if (.not.ok) error stop "fork"
  journal%grounded=.true.
  journal%question="retry without invented labels"
  journal%queued_team=.true.
  journal%step_tokens=15

  call ft_pi_checkpoint(snap,tree,journal,.false.,st)
  if (.not.ft_is_ok(st)) error stop "metadata save"
  call ft_pi_checkpoint(snap,tree,journal,.true.,st)
  if (ft_is_ok(st)) error stop "overwrite"
  call read_delete(snap,data)
  if (index(data,"private passage")/=0.or.index(data,"calc: 42")/=0.or.index(data,"team/source_check")/=0) &
    error stop "private evidence leak"
  call create(snap,data)
  call start(other,resumed)
  call ft_pi_restore(snap,other,resumed,st)
  if (.not.ft_is_ok(st)) error stop "metadata restore"
  if (other%active_branch/="other".or.other%head_id/=2.or.other%n_nodes/=2) error stop "branch"
  if (other%nodes(2)%content/=tree%nodes(2)%content.or.other%nodes(2)%parent_id/=1) error stop "inert data"
  if (resumed%files.or.resumed%attached/=0.or.resumed%sources/=2) error stop "permissions"
  if (.not.resumed%grounded.or..not.resumed%queued_team.or.resumed%step_tokens/=15) error stop "policy"
  if (resumed%question/=journal%question) error stop "queue"
  if (resumed%receipts(2)%outcome/="unverified".or.resumed%receipts(2)%excerpts/="") error stop "failed check"
  if (resumed%receipts(2)%labels/="[D1:L1][G1]".or.resumed%receipts(2)%tools/=1) error stop "receipt"
  call ft_pi_restore(snap,other,resumed,st)
  if (ft_is_ok(st)) error stop "overwrite session"
  call read_delete(snap,data)
  call ft_pi_attach(resumed,docs2,kg2,note,.false.,.false.,st)
  if (ft_is_ok(st)) error stop "bypass approval"
  call ft_pi_attach(resumed,docs2,kg2,source,.false.,.true.,st)
  if (ft_is_ok(st)) error stop "reorder sources"
  call read_delete(note,altered)
  call create(note,"BIRD")
  call ft_pi_attach(resumed,docs2,kg2,note,.false.,.true.,st)
  if (ft_is_ok(st).or.docs2%count/=0) error stop "changed text"
  call read_delete(note,altered)
  call create(note,"KITE")
  call ft_pi_attach(resumed,docs2,kg2,note,.false.,.true.,st)
  if (.not.ft_is_ok(st).or.docs2%count/=1) error stop "reattach"
  call read_delete(note,altered)
  call read_delete(source,altered)
  call create(source,raw//"!"//lf)
  call ft_pi_attach(resumed,docs2,kg2,source,.false.,.true.,st)
  if (ft_is_ok(st).or.kg2%n_edges/=0) error stop "changed graph"
  call read_delete(source,altered)
  call create(source,raw)
  call ft_pi_attach(resumed,docs2,kg2,source,.false.,.true.,st)
  if (.not.ft_is_ok(st).or.kg2%n_edges/=1.or.resumed%attached/=2) error stop "graph reattach"
  call read_delete(source,altered)

  call ft_pi_checkpoint(snap2,tree,journal,.true.,st)
  if (.not.ft_is_ok(st)) error stop "full checkpoint"
  call start(other,resumed)
  resumed%model="different"
  call ft_pi_restore(snap2,other,resumed,st)
  if (ft_is_ok(st).or.other%n_nodes/=0) error stop "wrong model"
  call start(other,resumed)
  resumed%step_tokens=8
  call ft_pi_restore(snap2,other,resumed,st)
  if (.not.ft_is_ok(st).or.resumed%step_tokens/=8) error stop "resume cannot expand token budget"
  if (resumed%receipts(2)%observations/="calc: 42") error stop "observation lost"
  if (resumed%receipts(2)%review/="team/source_check: REVISE") error stop "check lost"
  call read_delete(snap2,data)
  payload=data(:len(data)-64)
  call reject("FTPI0002"//payload(9:))
  call reject(payload//"x")
  call reject(payload(:len(payload)-1))
  call reject(payload(:16)//"99999999"//payload(25:))
  call reject(payload(:16)//"zzzzzzzz"//payload(25:))
  k=index(payload,"000000020000000100000004main00000009assistant")
  if (k==0) error stop "fixture node offset"
  call reject(payload(:k-1)//"00000001"//payload(k+8:))
  call reject(payload(:k+7)//"00000002"//payload(k+16:))
  k=index(payload,"private passage")
  call reject(payload(:k-1)//"X"//payload(k+1:))
  call reject(payload(:k-1)//achar(27)//payload(k+1:))
  call reject("x",.false.)
  call reject(repeat("x",4194305),.false.)
  call reject(payload//repeat("0",64),.false.)
  print '(a)',"test_checkpoint: immutable restore, approvals, receipt isolation and corrupt input passed"
contains
  subroutine start(t,journal_out)
    type(ft_session_tree_t),intent(out) :: t
    type(ft_pi_log_t),intent(out) :: journal_out
    call ft_tree_init(t)
    journal_out%model="fixture"
    journal_out%ctx=2048
    journal_out%step_tokens=64
  end subroutine
  subroutine reject(text,sign)
    character(*),intent(in) :: text
    logical,optional,intent(in) :: sign
    character(64) :: digest
    character(:),allocatable :: discarded
    call start(other,resumed)
    if (present(sign)) then
      call create(bad,text)
    else
      call ft_sha256_string(text,digest)
      call create(bad,text//digest)
    end if
    call ft_pi_restore(bad,other,resumed,st)
    if (ft_is_ok(st).or.other%n_nodes/=0.or.resumed%sources/=0.or..not.resumed%files) error stop "accepted corrupt state"
    call read_delete(bad,discarded)
  end subroutine
  subroutine create(path,text)
    character(*),intent(in) :: path,text
    integer :: u
    open(newunit=u,file=path,status="replace",access="stream",form="unformatted")
    write(u) text
    close(u)
  end subroutine
  subroutine read_delete(path,text)
    character(*),intent(in) :: path
    character(:),allocatable,intent(out) :: text
    integer :: u,n
    open(newunit=u,file=path,status="old",access="stream",form="unformatted")
    inquire(unit=u,size=n)
    allocate(character(n)::text)
    read(u) text
    close(u,status="delete")
  end subroutine
end program test_checkpoint
