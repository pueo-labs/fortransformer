!> Offline checks for the read-only two-run text comparison.
program test_compare
  use sc_text, only: sc_path_is_safe, sc_clean, sc_word
  use sc_namelist, only: sc_settings_t, sc_change_t, sc_nml_parse, sc_nml_diff
  use sc_compare, only: sc_pair_t, sc_limits_t, sc_pair_add, sc_pair_ranks, sc_load_manifest, &
                        sc_compare_runs, SC_MAX_GROUPS
  implicit none
  character(*), parameter :: LF = achar(10)
  character(80) :: why

  call test_paths()
  call test_namelist()
  call test_pair()
  call test_generated()
  call test_hostile()
  print "(a)", "test_compare: all checks passed"

contains

  subroutine need(ok, what)
    logical, intent(in) :: ok
    character(*), intent(in) :: what
    if (.not. ok) error stop "test_compare: " // what
  end subroutine need

  subroutine has(t, part)
    character(*), intent(in) :: t, part
    if (index(t, part) == 0) print "(a)", t
    call need(index(t, part) > 0, "report lacks: " // part)
  end subroutine has

  subroutine put(path, text)
    character(*), intent(in) :: path, text
    integer :: u
    open (newunit=u, file=path, access="stream", form="unformatted", status="replace", action="write")
    write (u) text
    close (u)
  end subroutine put

  subroutine remove(path)
    character(*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine remove

  subroutine test_paths()
    call need(sc_path_is_safe("run_a/rsl.error.0000"), "plain path refused")
    call need(sc_path_is_safe("a..b/namelist.input"), "dots inside a name refused")
    call need(.not. sc_path_is_safe("/etc/namelist.input"), "absolute path")
    call need(.not. sc_path_is_safe("../namelist.input"), "parent path")
    call need(.not. sc_path_is_safe("run/../../namelist.input"), "inner parent path")
    call need(.not. sc_path_is_safe("run/./namelist.input"), "dot segment")
    call need(.not. sc_path_is_safe("run/.. /namelist.input"), "padded parent segment")
    call need(.not. sc_path_is_safe("run//namelist.input"), "empty segment")
    call need(.not. sc_path_is_safe("C:/namelist.input"), "drive path")
    call need(.not. sc_path_is_safe("C:namelist.input"), "drive-relative path")
    call need(.not. sc_path_is_safe("\\host\namelist.input"), "network path")
    call need(.not. sc_path_is_safe("run/"), "trailing separator")
    call need(.not. sc_path_is_safe(""), "empty path")
    call need(sc_clean("a" // achar(27) // achar(0) // char(155) // achar(9) // "b") == "a??? b", "clean")
    call need(sc_word("an error: x", "error") .and. .not. sc_word("ierror=0", "error"), "word match")
  end subroutine test_paths

  subroutine test_namelist()
    type(sc_settings_t), allocatable :: a, b
    type(sc_change_t), allocatable :: c(:)
    integer :: n
    allocate (a, b)
    call sc_nml_parse("&Domains" // LF // " E_WE = 41, 41," // LF // " name = 'A = B ! c' ! note" // LF // &
                      " dx = 1," // LF // "      2," // LF // " dx = 3" // LF // "/" // LF, a)
    call sc_nml_parse("&domains" // achar(13) // LF // "e_we=41,41" // achar(13) // LF // &
                      "name='a = B ! c'" // LF // "dx=3" // LF // "new=1" // LF // "&end" // LF, b)
    call need(a%unparsed == 0 .and. b%unparsed == 0, "supported namelist not parsed")
    call sc_nml_diff(a, b, c, n)
    call need(n == 2, "namelist difference count")
    call need(c(1)%key == "domains%name" .and. c(1)%a == "'A = B ! c'", "quoted value")
    call need(c(2)%key == "domains%new" .and. c(2)%a == "(not set)" .and. c(2)%line_b == 5, "added key")
    call sc_nml_parse("stray = 1" // LF // "&g" // LF // "a=1, b=2" // LF // "/", a)
    call need(a%unparsed == 2, "unsupported lines not counted")
  end subroutine test_namelist

  subroutine test_pair()
    type(sc_pair_t) :: pair
    character(:), allocatable :: t, again
    call sc_load_manifest("test/fixtures/pair.manifest", pair, why)
    call need(len_trim(why) == 0, "manifest: " // why)
    call sc_compare_runs(pair, sc_limits_t(), t)
    call has(t, "FIRST OBSERVED ERROR B: rank 2, B/rsl.error.0002:7, model time 2000-01-01_00:02:00")
    call has(t, "This is not rank 0.")
    call has(t, "Order: earliest among the files read")
    call has(t, "temperature is NaN at i=17 k=3")
    call has(t, "domains%time_step: 12 [A/namelist.input:8] -> 60 [B/namelist.input:8]")
    call has(t, "B rsl.error: MISSING SHARDS 1, ranks 3")
    call has(t, "Some shards were not read.")
    call has(t, "fatal (downstream) B/rsl.error.0002:10 x4 in 3 files")
    call has(t, "x2 in 2 files")
    call has(t, "FIELD DATA: unavailable.")
    call has(t, "B/wrfout_d01_2000-01-01: listed, not opened")
    call has(t, "ROOT CAUSE: not determined")
    call has(t, "Not WRF support.")
    call need(index(t, "1. fatal B/") < index(t, "(downstream)"), "downstream message ranked first")
    call sc_compare_runs(pair, sc_limits_t(), again)
    call need(t == again, "report is not repeatable")
  end subroutine test_pair

  !> Small logs written here: unknown order, inferred ranks, oversize and
  !> missing files, control characters, long lines, too many messages.
  subroutine test_generated()
    type(sc_pair_t) :: pair
    character(:), allocatable :: t, noise
    character(8) :: tag
    integer :: i
    call put("rsl.error.0001", "ERROR: first " // achar(27) // "]0;x" // achar(7) // LF // &
             repeat("y", 5000) // LF // "no error here" // achar(13) // LF)
    call put("rsl.error.0002", "ERROR: other")
    call sc_pair_add(pair, 2, "rsl.error.0001", why)
    call sc_pair_add(pair, 2, "rsl.error.0002", why)
    call sc_pair_add(pair, 1, "rsl.error.0004", why)
    call sc_compare_runs(pair, sc_limits_t(), t)
    call has(t, "Order: NOT ESTABLISHED.")
    call has(t, "B rsl.error: read 2 of 5 ranks (count inferred)")
    call has(t, "A/rsl.error.0004: listed but not used, missing")
    call has(t, "ERROR: first ?]0;x?")
    call has(t, "1 lines were cut at 512 bytes")
    call has(t, "CHANGED SETTINGS: unavailable, A namelist.input not listed")
    call need(index(t, achar(27)) == 0 .and. index(t, achar(7)) == 0, "control character in report")
    call sc_compare_runs(pair, sc_limits_t(max_file_bytes=100), t)
    call has(t, "B/rsl.error.0001: listed but not used, oversize")
    call has(t, "FIRST OBSERVED ERROR B: rank 2")
    noise = ""
    do i = 1, SC_MAX_GROUPS + 5
      write (tag, "(2a)") achar(97 + mod(i, 26)), achar(97 + i / 26)
      noise = noise // "ERROR: kind " // trim(tag) // LF
    end do
    call put("rsl.error.0001", noise)
    call sc_compare_runs(pair, sc_limits_t(), t)
    call has(t, "lines beyond the limit of 256 distinct messages")
    call has(t, "further messages not shown")
    call remove("rsl.error.0001")
    call remove("rsl.error.0002")
  end subroutine test_generated

  subroutine test_hostile()
    type(sc_pair_t) :: pair
    call refuse("a file ../rsl.error.0000")
    call refuse("a file /tmp/rsl.error.0000")
    call refuse("a file C:/rsl.error.0000")
    call refuse("a file run/../../rsl.error.0000")
    call refuse("a file private_notes.txt")
    call refuse("a file rsl.error.00x0")
    call refuse("c file rsl.error.0000")
    call refuse("a ranks -4")
    call refuse("a ranks 999999")
    call refuse("a shell rm")
    call refuse("a file rsl.error.0000" // LF // "a file sub/rsl.error.0000")
    call refuse("a file " // repeat("d/", 300) // "rsl.error.0000")
    call sc_load_manifest("no_such.manifest", pair, why)
    call need(why == "manifest is missing", "missing manifest")
    call sc_pair_ranks(pair, 1, 0, why)
    call need(len_trim(why) > 0, "zero ranks accepted")
  end subroutine test_hostile

  subroutine refuse(text)
    character(*), intent(in) :: text
    type(sc_pair_t) :: pair
    call put("test_compare.tmp", text)
    call sc_load_manifest("test_compare.tmp", pair, why)
    call remove("test_compare.tmp")
    call need(index(why, "manifest line") == 1, "manifest accepted: " // text)
  end subroutine refuse

end program test_compare
