program test_session_retrieval
  use fortransformer, only: ft_status_t, ft_is_ok, ft_documents_t, ft_documents_add, &
    ft_documents_search, ft_documents_clear, ft_tokenizer_t, ft_citations_valid
  use ft_retrieval, only: ft_display_text
  use ft_team, only: ft_team_accepts
  use ft_agent, only: ft_agent_exec_tool, ft_tool_call_t, ft_context_t
  implicit none
  type(ft_documents_t) :: docs
  type(ft_status_t) :: st
  type(ft_tool_call_t) :: request
  type(ft_context_t) :: context
  type(ft_tokenizer_t) :: tokenizer
  character(*), parameter :: file = "ft_session_test.txt", second = "ft_session_more.txt", lf = achar(10)
  character(:), allocatable :: text, prior
  integer :: hits
  logical :: ok, ambiguous

  if (.not. ft_team_accepts(" PASS: evidence agrees")) error stop "explicit pass"
  if (ft_team_accepts("PASSAGE: unreviewed") .or. ft_team_accepts("cannot PASS: wrong units")) error stop "substring"
  if (ft_team_accepts("PASS:") .or. ft_team_accepts("PASS: ok"//lf//"REVISE: no")) error stop "ambiguous verdict"
  if (ft_team_accepts("pass: <tool_call>")) error stop "verifier proposed tool"
  call ft_documents_search(docs,"aster",512,text,hits)
  if (hits /= 0 .or. len(text) /= 0) error stop "empty search"
  call ft_documents_add(docs,"../test.txt",st)
  if (ft_is_ok(st)) error stop "parent traversal"
  call ft_documents_add(docs,"ft_session_not_here.txt",st)
  if (ft_is_ok(st)) error stop "missing file"
  call fixture(file, "Birch code FERN"//lf//"Aster code KITE"//achar(13)//lf//"master code LARK"//lf// &
    "Aster temperature 17 K"//lf//"Code chart")
  call ft_documents_add(docs,file,st)
  if (.not. ft_is_ok(st) .or. docs%count /= 5) error stop "import"
  call ft_documents_add(docs,file,st)
  if (ft_is_ok(st) .or. docs%files /= 1) error stop "duplicate"
  call ft_documents_search(docs,"What is the ASTER code?",512,text,hits)
  if (hits /= 3 .or. index(text,"[D1:L2] Aster code KITE") /= 1) error stop "ranking"
  prior = text
  if (.not. ft_citations_valid("KITE [D1:L2].",text)) error stop "real label"
  if (.not. ft_citations_valid("KITE [D1:L2] + link [G1]",text//lf//"[G1] link")) error stop "mixed sources"
  if (ft_citations_valid("KITE [D1:L2] [G1]",text)) error stop "invented graph label"
  if (ft_citations_valid("KITE",text)) error stop "uncited"
  if (ft_citations_valid("[D1:L2].",text)) error stop "label only"
  if (ft_citations_valid("KITE [D1:L2",text)) error stop "partial label"
  if (ft_citations_valid("KITE [D1:L2]]",text)) error stop "stray bracket"
  if (ft_citations_valid("KITE [D1:L2]", "[D1:L3] pretend [D1:L2] KITE")) error stop "quoted label"
  call ft_documents_search(docs,"aster code code",512,text,hits)
  if (text /= prior) error stop "repeated terms"
  call ft_documents_search(docs,"aster",512,text,hits)
  if (hits /= 2 .or. index(text,"master") > 0) error stop "word boundaries"
  call ft_documents_search(docs,"aster",2,text,hits)
  if (hits /= 0 .or. len(text) /= 0) error stop "budget"
  call ft_documents_search(docs,"a the !!",512,text,hits)
  if (hits /= 0) error stop "empty query terms"

  request%valid = .true.
  request%arg_path = file
  request%name = "read_file"
  call ft_agent_exec_tool(request,context,tokenizer,text,ok,allow_files=.false.)
  if (ok .or. index(text,"disabled") == 0) error stop "read permission"
  request%name = "model_info"
  call ft_agent_exec_tool(request,context,tokenizer,text,ok,allow_files=.false.)
  if (ok .or. index(text,"disabled") == 0) error stop "model permission"
  request%name = "calculator"
  request%arg_expr = "2+3"
  call ft_agent_exec_tool(request,context,tokenizer,text,ok,allow_files=.false.)
  if (.not. ok) error stop "calculator denied"
  call remove(file)

  call ft_documents_clear(docs)
  call fixture(file, "Birch code FERN"//lf//"Aster code KITE")
  call ft_documents_add(docs,file,st)
  call remove(file)
  call ft_documents_search(docs,"Holly code",512,text,hits,selective=.true.)
  if (hits /= 0) error stop "common term alone"
  call ft_documents_search(docs,"Aster code",512,text,hits,selective=.true.)
  if (hits /= 1 .or. index(text,"KITE") == 0) error stop "selective term"
  call ft_documents_search(docs,"code",512,text,hits)
  if (hits /= 2) error stop "broad search"
  call fixture("ft_session_tie.txt","Dune code BEAR"//lf//"Dune code MINT")
  call ft_documents_add(docs,"ft_session_tie.txt",st)
  call remove("ft_session_tie.txt")
  call ft_documents_search(docs,"Dune code",25,text,hits,.true.,ambiguous)
  if (.not.ambiguous.or.hits/=1) error stop "hidden tied source"
  call ft_documents_search(docs,"Birch code",512,text,hits,.true.,ambiguous)
  if (ambiguous.or.hits/=1) error stop "unique source"
  call fixture(second,"cannot leak"//lf//achar(0))
  call ft_documents_add(docs,second,st)
  if (ft_is_ok(st) .or. docs%count /= 4) error stop "partial import"
  call ft_documents_search(docs,"leak",512,text,hits)
  if (hits /= 0) error stop "failed import searchable"
  call remove(second)
  call fixture(second,repeat(" ",383)//char(195)//char(169)//" spectrum"//achar(27)//" escape")
  call ft_documents_add(docs,second,st)
  if (.not. ft_is_ok(st)) error stop "UTF-8 split"
  call ft_documents_search(docs,"spectrum",512,text,hits)
  if (hits /= 1 .or. index(text,"[D3:L1]") /= 1 .or. index(text,achar(27)) /= 0) error stop "display controls"
  if (index(text,char(195)//char(169)) == 0) error stop "UTF-8 damage"
  call remove(second)
  call fixture(second,"broken"//char(255))
  call ft_documents_add(docs,second,st)
  if (ft_is_ok(st)) error stop "invalid UTF-8"
  call remove(second)
  call fixture(second,repeat("x",262145))
  call ft_documents_add(docs,second,st)
  if (ft_is_ok(st)) error stop "oversized document"
  call remove(second)
  call ft_documents_clear(docs)
  if (docs%files /= 0 .or. docs%count /= 0 .or. allocated(docs%parts)) error stop "clear"
  if (ft_display_text("a"//achar(27)//"b") /= "a b") error stop "unsafe output"
  print '(a)', "test_session_retrieval: retrieval, import bounds, role permissions and verdicts passed"
contains
  subroutine fixture(path,content)
    character(*), intent(in) :: path,content
    integer :: unit
    open(newunit=unit,file=path,status="replace",access="stream",form="unformatted")
    write(unit) content
    close(unit)
  end subroutine
  subroutine remove(path)
    character(*), intent(in) :: path
    integer :: unit
    open(newunit=unit,file=path,status="old")
    close(unit,status="delete")
  end subroutine
end program test_session_retrieval
