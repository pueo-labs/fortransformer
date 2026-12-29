! Run every command of the program on small generated models and check the exit
! status and the output. Any command that --help lists and no case here covers
! is a failure, so a new command needs a case.
!
!   check_commands PROGRAM
!
! Run it in an empty directory. Its files start with "cmd-" and are removed.
program check_commands
  use, intrinsic :: iso_fortran_env, only: error_unit
  use fortransformer, only: ft_status_t, ft_is_ok
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_qwen2_gguf
  implicit none
  character(len=*), parameter :: LF = new_line("a"), Q = '"'
  character(len=*), parameter :: M = " cmd-model.gguf ", C = " cmd-chat.gguf "
  character(len=*), parameter :: FILES(16) = [character(len=20) :: "cmd-model.gguf", "cmd-chat.gguf", &
    "cmd-text.txt", "cmd-suite.tsv", "cmd-schema.json", "cmd-list.json", "cmd-code.f90", "cmd-receipt.txt", &
    "cmd-agent-rec.txt", "cmd-team-rec.txt", &
    "cmd-trace.md", "cmd-in.txt", "cmd-out.txt", "cmd-err.txt", "cmd-file.sig", "cmd-prefix.ftkv"]
  character(len=:), allocatable :: program_path, covered, key, first
  type(ft_status_t) :: st
  logical :: windows
  integer :: cases, failures

  program_path = argument(1)
  if (len(program_path) == 0) error stop "usage: check_commands PROGRAM"
  ! Only Windows programs are found by a name that ends in .exe.
  windows = index(program_path, ".exe") > 0
  if (windows) then
    if (index(program_path, " ") > 0) error stop "check_commands: use a path without spaces on Windows"
    program_path = backslashes(program_path)
  end if
  covered = " "
  cases = 0
  failures = 0
  call ft_gen_synthetic_llama_f32_gguf("cmd-model.gguf", 1, 32, 4, 2, 64, 64, .true., .false., st)
  if (.not. ft_is_ok(st)) error stop "cannot write cmd-model.gguf"
  call ft_gen_synthetic_qwen2_gguf("cmd-chat.gguf", 1, 16, 2, 1, 32, 8192, .true., st)
  if (.not. ft_is_ok(st)) error stop "cannot write cmd-chat.gguf"
  call put("cmd-text.txt", "he said hello world")
  call put("cmd-suite.tsv", "one"//achar(9)//"he"//achar(9)//"he"//LF)
  call put("cmd-schema.json", '{"type":"object","properties":{"state":{"type":"string",'// &
                              '"enum":["on","off"]}},"required":["state"]}')
  call put("cmd-list.json", '{"type":"object","properties":{"bits":{"type":"array",'// &
                            '"minItems":2,"maxItems":2,"items":{"type":"integer","enum":[7]}}}}')
  call put("cmd-code.f90", "module alpha"//LF//"use beta"//LF//"end module alpha"//LF)

  ! Generate
  call check("ask --raw -n 2"//M//"he", 0, "")
  call check("ask --raw --json -n 2"//M//"he", 0, '"continuation":')
  call check("ask --raw --schema cmd-schema.json"//M//"he", 0, '{"state": "o')
  call check("ask --raw --namelist --schema cmd-schema.json"//M//"he", 0, "&result state = 'o")
  call check("ask --raw --schema cmd-list.json"//M//"he", 0, '{"bits": [7, 7]}')
  call check("ask --raw --namelist --schema cmd-list.json"//M//"he", 0, &
             "&result bits(1) = 7, bits(2) = 7, bits_count = 2 /")
  call check("ask --raw --choices on,off --json"//M//"he", 0, '"prob":')
  call check("chat --plain -n 2"//M, 1, "cannot answer in chat", input="hello"//LF)
  call check("ask"//M, 2, "needs a prompt")
  call check("chat --plain --chat chatml -n 2"//C, 0, "", input="hello"//LF//"/quit"//LF)
  call check("run --plain -n 3"//M//"he", 0, "")
  call check("run --plain -n 2 --save-kv cmd-prefix.ftkv"//M//Q//"hello world"//Q, 0, "")
  call check("run --json --load-kv cmd-prefix.ftkv --choices on,off"//M//Q//"hello world"//Q, 0, '"cached_tokens":2')
  call check("run --json --load-kv cmd-prefix.ftkv --schema cmd-schema.json"//M//Q//"hello world"//Q, 0, '"cached_tokens":2')
  call check("run --json -n 3 --receipt cmd-receipt.txt"//M//"he", 0, '"')
  call check("replay"//M//"cmd-receipt.txt", 0, "same bits")
  call check("replay --ref"//M//"cmd-receipt.txt", 0, "all 3 steps match")
  call check("replay"//C//"cmd-receipt.txt", 1, "error")

  ! Three ways through the same model must agree.
  call check("run --plain -n 8 --par"//M//"he", 0, "")
  first = contents("cmd-out.txt")
  call check("run --plain -n 8 --opt"//M//"he", 0, first)
  call check("run --plain -n 8 --ref"//M//"he", 0, first)

  ! Inspect and measure
  call check("info"//M, 0, "exact=YES")
  call check("info --json"//M, 0, '"arch":"llama"')
  call check("info --sha256"//M, 0, "sha256")
  call check("info cmd-text.txt", 1, "error")
  call check("models"//M//C, 0, "mini-qwen2")
  call check("tokenize --ids"//M//Q//"hello world"//Q, 0, "[1, 271, 276]")
  call check("tokenize --count"//M//Q//"hello world"//Q, 0, "tokens=3")
  call check("tokenize --decode"//M//"1,271,276", 0, "hello world")
  call check("tokenize --vocab"//M//"he", 0, "268")
  call check("tokenize --file"//M//"cmd-text.txt", 0, "token_count=9")
  call check("probs --top-k 3"//M//"he", 0, "distribution")
  call check("probs --json --top-k 3"//M//"he", 0, '"top":')
  call check("attn --layer 1 --head 1"//M//Q//"hello world"//Q, 0, "100.0%")
  call check("attn --layer 9"//M//"he", 1, "layer")
  call check("lava --svg --still", 0, "<svg")
  call check("embed --json"//M//"he hello", 0, '"dim":32')
  call check("embed --pooling mean"//M//"he hello", 0, "COSINE")
  call check("ppl"//M//Q//"he said hello world"//Q, 0, "evaluated=8")
  call check("ppl --file cmd-text.txt"//M, 0, "evaluated=8")
  call check("eval -n 2 --suite cmd-suite.tsv"//C, 0, "/1 (")
  call check("diff"//M//M//"he", 0, "top1=MATCH")
  call check("diff"//M//C//"he", 1, "error")
  call check("imatrix"//M//Q//"hello world"//Q, 0, "calibration_tokens=3")
  call check("bench --pp 4 --tg 2 --reps 5"//M, 0, "tok/s")
  call check("doctor", 0, "compiler")
  call check("sign --passphrase-stdin cmd-text.txt cmd-file.sig", 0, "public_key", input="a test secret"//LF)
  key = word_after(contents("cmd-out.txt"), "public_key")
  call check("verify cmd-text.txt cmd-file.sig "//key, 0, "")
  call check("verify cmd-suite.tsv cmd-file.sig "//key, 1, "")

  ! Agents and protocols
  call check("agent --json --max-steps 1 -n 2 --receipt cmd-agent-rec.txt"//C//"goal", 0, '"stop_reason":"answered"')
  call check("replay"//C//"cmd-agent-rec.txt", 0, "same bits")
  call check("replay --ref"//C//"cmd-agent-rec.txt", 0, "model steps")
  call check("agent --temp 0.5 --receipt cmd-agent-rec.txt"//C//"goal", 2, "greedy")
  call check("agent"//C, 2, "needs a goal")
  call check("team --json --max-rounds 1 --max-steps 1 -n 2 --kv-pool 8 " // &
             "--receipt cmd-team-rec.txt --save-trace cmd-trace.md"//C//"goal", &
             0, '"stop_reason":"answered"')
  call check("replay"//C//"cmd-team-rec.txt", 0, "board posts")
  call check("pi -n 2"//C, 0, "nodes=0", input="/context"//LF//"/quit"//LF)
  call check("graph --query alpha cmd-code.f90", 0, "beta")
  call check("graph --json cmd-code.f90", 0, '"triples":')
  call check("graph --imports --calls --query ft_kv_cache::ft_kv_cache_reset src/engine/ft_agent.f90", 0, "ft_agent::ft_agent_run")
  call check("mcp", 0, '"serverInfo"', &
             input='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'//LF)
  call check("a2a --card", 0, '"protocolVersion"')
  call check("a2a --serve", 0, '"error"', input='{"jsonrpc":"2.0","id":1,"method":"none"}'//LF)

  call check("--version", 0, "fortransformer ")
  call check("nonsense", 2, "")
  call check_help()
  call clean()
  print '(a,i0,a,i0,a)', "check_commands: ", cases, " runs, ", failures, " failed"
  if (failures > 0) error stop 1

contains

  !> Run one command. Its exit status must match, and its output or its error
  !> text must hold want.
  subroutine check(arguments, status, want, input)
    character(len=*), intent(in) :: arguments, want
    integer, intent(in) :: status
    character(len=*), intent(in), optional :: input
    character(len=:), allocatable :: line, text
    integer :: exit_status, command_status

    call put("cmd-in.txt", "")
    if (present(input)) call put("cmd-in.txt", input)
    line = arguments//" <cmd-in.txt >cmd-out.txt 2>cmd-err.txt"
    ! Compilers call the Windows shell in different ways, and it drops the first
    ! quote of a line in some of them. So there is none.
    if (windows) then
      line = program_path//" "//line
    else
      line = Q//program_path//Q//" "//line
    end if
    exit_status = -1
    call execute_command_line(line, exitstat=exit_status, cmdstat=command_status)
    cases = cases + 1
    covered = covered//word_after(" "//arguments, " ")//" "
    text = contents("cmd-out.txt")//contents("cmd-err.txt")
    if (command_status == 0 .and. exit_status == status .and. index(text, want) > 0) return
    failures = failures + 1
    write (error_unit, '(a,2(a,i0))') "FAILED "//arguments, ": status ", exit_status, ", expected ", status
    if (index(text, want) == 0) write (error_unit, '(a)') "  the output lacks: "//want
    write (error_unit, '(a)') text(:min(len(text), 2000))
  end subroutine check

  !> Every command in the list of --help must answer --help itself, and have a
  !> case above.
  subroutine check_help()
    character(len=:), allocatable :: list, line, name, known
    integer :: at, next, comma

    known = covered
    call check("--help --no-color", 0, "Quick start")
    list = contents("cmd-out.txt")
    at = 1
    do while (at <= len(list))
      next = index(list(at:), LF)
      if (next == 0) next = len(list) - at + 2
      line = list(at:at + next - 2)
      at = at + next
      if (len(line) < 30) cycle
      if (line(:2) /= "  " .or. scan(line(3:3), "abcdefghijklmnopqrstuvwxyz") == 0) cycle
      line = trim(line(3:28))//","
      do while (len(line) > 0)
        comma = index(line, ",")
        name = trim(adjustl(line(:comma - 1)))
        line = line(comma + 1:)
        call check(name//" --help", 0, "Usage: fortransformer "//name)
        if (index(known, " "//name//" ") > 0) cycle
        failures = failures + 1
        write (error_unit, '(a)') "FAILED "//name//" has no case in check_commands.f90"
      end do
    end do
    if (cases < 60) then
      failures = failures + 1
      write (error_unit, '(a)') "FAILED the list of commands in --help was not understood"
    end if
  end subroutine check_help

  function argument(position) result(text)
    integer, intent(in) :: position
    character(len=:), allocatable :: text
    integer :: n
    call get_command_argument(position, length=n)
    allocate (character(len=n) :: text)
    if (n > 0) call get_command_argument(position, text)
  end function argument

  function backslashes(path) result(text)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: text
    integer :: i
    text = path
    do i = 1, len(text)
      if (text(i:i) == "/") text(i:i) = "\"
    end do
  end function backslashes

  function word_after(text, label) result(word)
    character(len=*), intent(in) :: text, label
    character(len=:), allocatable :: word
    integer :: at
    word = ""
    at = index(text, label)
    if (at == 0) return
    word = adjustl(text(at + len(label):))
    word = word(:scan(word//" ", " "//achar(13)//LF) - 1)
  end function word_after

  subroutine put(path, text)
    character(len=*), intent(in) :: path, text
    integer :: u
    open (newunit=u, file=path, access="stream", form="unformatted", status="replace", action="write")
    write (u) text
    close (u)
  end subroutine put

  function contents(path) result(text)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: text
    integer :: u, n, rc
    text = ""
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="read", iostat=rc)
    if (rc /= 0) return
    inquire (unit=u, size=n)
    if (n > 0) then
      deallocate (text)
      allocate (character(len=n) :: text)
      read (u) text
    end if
    close (u)
  end function contents

  subroutine clean()
    integer :: i, u, rc
    do i = 1, size(FILES)
      open (newunit=u, file=trim(FILES(i)), status="old", iostat=rc)
      if (rc == 0) close (u, status="delete")
    end do
  end subroutine clean
end program check_commands
