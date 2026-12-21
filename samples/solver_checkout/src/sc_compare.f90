!> Read-only two-run comparison of WRF-style text logs. It opens only files the
!> caller lists. It reports what the text says and in what order. It does not
!> establish a root cause and does not read any field file.
module sc_compare
  use sc_text, only: sc_lower, sc_clean, sc_itoa, sc_read_text, sc_next_line, sc_basename, &
                     sc_dirname, sc_path_is_safe, sc_word, sc_add
  use sc_namelist, only: sc_settings_t, sc_change_t, sc_nml_parse, sc_nml_diff
  implicit none
  private

  integer, parameter :: KIND_NML = 1, KIND_ERR = 2, KIND_OUT = 3, KIND_FIELD = 4
  integer, parameter :: MAX_RANK = 99999
  integer, parameter, public :: SC_MAX_INPUTS = 4096
  integer, parameter, public :: SC_MAX_GROUPS = 256
  integer, parameter :: LINE_KEEP = 512
  character(7), parameter :: LEVEL(3) = [character(7) :: "warning", "error", "fatal"]

  type, public :: sc_limits_t
    integer :: max_file_bytes = 16 * 1024 * 1024
    integer :: max_shown = 12
  end type sc_limits_t

  type :: input_t
    integer :: run = 0, kind = 0, rank = -1
    character(:), allocatable :: path
    character(80) :: name = ""
    character(12) :: state = ""
  end type input_t

  type, public :: sc_pair_t
    private
    integer :: n = 0
    integer :: ranks(2) = 0
    character(120) :: id(2) = "not supplied"
    type(input_t), allocatable :: input(:)
  end type sc_pair_t

  !> One group of identical messages, positioned at its earliest occurrence.
  type :: group_t
    integer :: level = 0
    logical :: downstream = .false.
    character(LINE_KEEP) :: key = "", text = ""
    character(80) :: name = ""
    integer :: line = 0, rank = -1, count = 0, files = 0, last_input = 0
    character(19) :: when = ""
  end type group_t

  !> First error in one file. The order inside one file is certain.
  type :: first_t
    integer :: line = 0, rank = -1
    character(19) :: when = ""
    character(80) :: name = ""
    character(LINE_KEEP) :: key = "", text = "", message = ""
  end type first_t

  type :: scan_t
    integer :: n = 0, lost = 0, cut_lines = 0, n_first = 0
    type(group_t) :: g(SC_MAX_GROUPS)
    type(first_t), allocatable :: first(:)
  end type scan_t

  public :: sc_pair_add, sc_pair_ranks, sc_pair_id, sc_load_manifest, sc_compare_runs

contains

  subroutine sc_pair_ranks(pair, run, ranks, reason)
    type(sc_pair_t), intent(inout) :: pair
    integer, intent(in) :: run, ranks
    character(*), intent(out) :: reason
    reason = ""
    if (run < 1 .or. run > 2 .or. ranks < 1 .or. ranks > MAX_RANK + 1) then
      reason = "rank count must be 1 to 100000"
      return
    end if
    pair%ranks(run) = ranks
  end subroutine sc_pair_ranks

  subroutine sc_pair_id(pair, run, text)
    type(sc_pair_t), intent(inout) :: pair
    integer, intent(in) :: run
    character(*), intent(in) :: text
    if (run == 1 .or. run == 2) pair%id(run) = sc_clean(text)
  end subroutine sc_pair_id

  !> Register one explicitly named file. Only the file name decides its kind.
  subroutine sc_pair_add(pair, run, path, reason)
    type(sc_pair_t), intent(inout) :: pair
    integer, intent(in) :: run
    character(*), intent(in) :: path
    character(*), intent(out) :: reason
    type(input_t) :: f
    type(input_t), allocatable :: more(:)
    character(:), allocatable :: name
    integer :: i
    reason = ""
    name = sc_basename(path)
    f%run = run
    f%path = path
    if (run < 1 .or. run > 2) then
      reason = "run must be a or b"
    else if (len(name) == 0 .or. len(name) > 72) then
      reason = "bad file name"
    else if (name == "namelist.input") then
      f%kind = KIND_NML
    else if (index(name, "rsl.error.") == 1) then
      f%kind = KIND_ERR
      f%rank = rank_of(name(11:))
    else if (index(name, "rsl.out.") == 1) then
      f%kind = KIND_OUT
      f%rank = rank_of(name(9:))
    else if (index(name, "wrfout_") == 1 .or. index(name, "wrfinput_") == 1 .or. &
             index(name, "wrfrst_") == 1 .or. index(name, "wrfbdy_") == 1) then
      f%kind = KIND_FIELD
    else
      reason = "not an accepted file name"
    end if
    if (f%kind == KIND_ERR .or. f%kind == KIND_OUT) then
      if (f%rank < 0) reason = "rank suffix must be 4 or 5 digits"
    end if
    if (len_trim(reason) > 0) return
    f%name = achar(iachar("A") + run - 1) // "/" // sc_clean(name)
    if (.not. allocated(pair%input)) allocate (pair%input(64))
    do i = 1, pair%n
      if (pair%input(i)%run /= run .or. pair%input(i)%kind /= f%kind) cycle
      if (pair%input(i)%rank /= f%rank) cycle
      if (f%kind == KIND_FIELD .and. pair%input(i)%name /= f%name) cycle
      reason = "listed twice"
      return
    end do
    if (pair%n == SC_MAX_INPUTS) then
      reason = "too many files"
      return
    end if
    if (pair%n == size(pair%input)) then
      allocate (more(2 * pair%n))
      more(:pair%n) = pair%input
      call move_alloc(more, pair%input)
    end if
    pair%n = pair%n + 1
    pair%input(pair%n) = f
  end subroutine sc_pair_add

  pure integer function rank_of(s) result(r)
    character(*), intent(in) :: s
    integer :: ios
    r = -1
    if (len(s) < 4 .or. len(s) > 5) return
    if (verify(s, "0123456789") /= 0) return
    read (s, *, iostat=ios) r
    if (ios /= 0) r = -1
  end function rank_of

  !> Manifest lines: "a file PATH", "b file PATH", "a ranks N", "a id TEXT".
  !> Paths are relative to the manifest and may not leave its directory by name.
  subroutine sc_load_manifest(path, pair, reason)
    character(*), intent(in) :: path
    type(sc_pair_t), intent(out) :: pair
    character(*), intent(out) :: reason
    character(:), allocatable :: text, dir, rest
    character(LINE_KEEP) :: line
    character(64) :: why
    integer :: pos, row, run, k, n, ios
    logical :: cut
    call sc_read_text(path, 512 * 1024, text, reason)
    if (len_trim(reason) > 0) then
      reason = "manifest is " // trim(reason)
      return
    end if
    dir = sc_dirname(path)
    pos = 1
    row = 0
    do while (pos <= len(text))
      call sc_next_line(text, pos, line, cut)
      row = row + 1
      why = ""
      if (cut) why = "line too long"
      if (.not. cut) then
        if (len_trim(line) == 0 .or. line(1:1) == "#") cycle
        run = index("ab", line(1:1))
        if (run == 0 .or. line(2:2) /= " ") then
          why = "expected a or b"
        else
          rest = trim(adjustl(line(3:)))
          k = index(rest // " ", " ")
          select case (rest(:k - 1))
          case ("file")
            rest = trim(adjustl(rest(k:)))
            if (sc_path_is_safe(rest)) then
              call sc_pair_add(pair, run, dir // rest, why)
            else
              why = "path must be relative without parent segments"
            end if
          case ("ranks")
            rest = trim(adjustl(rest(k:)))
            n = 0
            ios = 1
            if (len(rest) > 0 .and. len(rest) < 7 .and. verify(rest, "0123456789") == 0) &
              read (rest, *, iostat=ios) n
            if (ios /= 0) n = 0
            call sc_pair_ranks(pair, run, n, why)
          case ("id")
            call sc_pair_id(pair, run, trim(adjustl(rest(k:))))
          case default
            why = "expected file, ranks or id"
          end select
        end if
      end if
      if (len_trim(why) > 0) then
        reason = "manifest line " // sc_itoa(row) // ": " // trim(why)
        return
      end if
    end do
  end subroutine sc_load_manifest

  subroutine sc_compare_runs(pair, limits, report)
    type(sc_pair_t), intent(inout) :: pair
    type(sc_limits_t), intent(in) :: limits
    character(:), allocatable, intent(out) :: report
    type(scan_t), allocatable :: s(:)
    type(sc_settings_t), allocatable :: nml(:)
    character(:), allocatable :: text
    character(12) :: nml_state(2)
    integer :: i, run, kind, rank, top
    logical :: gaps(2)
    logical, allocatable :: listed(:)
    allocate (s(2), nml(2))
    nml_state = "not listed"
    allocate (s(1)%first(pair%n), s(2)%first(pair%n))
    top = -1
    do i = 1, pair%n
      top = max(top, pair%input(i)%rank)
    end do
    allocate (listed(-1:top))
    listed = .false.
    do i = 1, pair%n
      listed(pair%input(i)%rank) = .true.
    end do
    ! Fixed order, so the order of arguments cannot change the report.
    do kind = KIND_NML, KIND_OUT
      do rank = -1, top
        if (.not. listed(rank)) cycle
        do i = 1, pair%n
          associate (f => pair%input(i))
            if (f%kind /= kind .or. f%rank /= rank) cycle
            call sc_read_text(f%path, limits%max_file_bytes, text, f%state)
            if (kind == KIND_NML) then
              nml_state(f%run) = f%state
              if (len_trim(f%state) == 0) call sc_nml_parse(text, nml(f%run))
            else if (len_trim(f%state) == 0) then
              call scan_log(text, f, i, s(f%run))
            end if
          end associate
        end do
      end do
    end do

    report = ""
    call sc_add(report, "RUN COMPARISON (read-only, text logs, no model used)")
    call sc_add(report, "Not WRF support. Output is triage evidence, not a verified root cause.")
    do run = 1, 2
      call sc_add(report, "Run " // tag(run) // " identity as supplied by the user: " // trim(pair%id(run)))
    end do
    call write_inputs(pair, top, gaps, report)
    call write_settings(nml, nml_state, report)
    do run = 1, 2
      call write_first(run, s(run), gaps(run), report)
    end do
    do run = 1, 2
      call write_groups(run, s, limits%max_shown, report)
    end do
    call write_fields(pair, report)
    call sc_add(report, "ROOT CAUSE: not determined by this report")
  end subroutine sc_compare_runs

  pure character function tag(run)
    integer, intent(in) :: run
    tag = achar(iachar("A") + run - 1)
  end function tag

  subroutine scan_log(text, f, id, s)
    character(*), intent(in) :: text
    type(input_t), intent(in) :: f
    integer, intent(in) :: id
    type(scan_t), intent(inout) :: s
    character(LINE_KEEP) :: line, low
    character(19) :: now
    integer :: pos, row, level, k, fatal_row
    logical :: cut, down, after_fatal, seen_error
    now = ""
    pos = 1
    row = 0
    fatal_row = 0
    after_fatal = .false.
    seen_error = .false.
    do while (pos <= len(text))
      call sc_next_line(text, pos, line, cut)
      row = row + 1
      if (cut) s%cut_lines = s%cut_lines + 1
      if (len_trim(line) == 0) cycle
      low = sc_lower(line)
      k = find_time(line)
      if (k > 0) now = line(k:k + 18)
      call classify(trim(low), level, down)
      ! The message proper follows the line that names the source file.
      if (after_fatal .and. verify(trim(line), "- ") > 0) then
        if (level == 0) down = .false.
        level = 3
        after_fatal = .false.
        if (seen_error) then
          if (s%first(s%n_first)%line == fatal_row) s%first(s%n_first)%message = line
        end if
      end if
      if (index(low, "fatal called from file") > 0) then
        after_fatal = .true.
        fatal_row = row
      end if
      if (level == 0) cycle
      call add_group(s, line, low, f, id, row, now, level, down)
      if (level >= 2 .and. .not. down .and. .not. seen_error) then
        seen_error = .true.
        s%n_first = s%n_first + 1
        s%first(s%n_first) = first_t(row, f%rank, now, f%name, fold(low), line, "")
      end if
    end do
  end subroutine scan_log

  !> Fixed phrases. Downstream marks messages that report another process
  !> ending, so they cannot be the first error.
  pure subroutine classify(low, level, down)
    character(*), intent(in) :: low
    integer, intent(out) :: level
    logical, intent(out) :: down
    down = any_of(low, [character(26) :: "mpi_abort", "abort(", "killed by signal", &
                        "exit code", "terminating the job", "job aborted", "cancelled"])
    level = 0
    if (down) then
      level = 3
    else if (index(low, "fatal called") > 0) then
      if (index(low, "from file") > 0) level = 3      ! otherwise a banner line
    else if (sc_word(low, "fatal") .or. &
             any_of(low, [character(26) :: "forrtl: severe", "sigsegv", "segmentation fault", &
                          "floating point exception", "floating-point exception"])) then
      level = 3
    else if (sc_word(low, "error") .and. index(low, "rsl.error") == 0) then
      level = 2
    else if (sc_word(low, "nan") .or. index(low, "did not converge") > 0) then
      level = 2
    else if (sc_word(low, "warning") .or. index(low, "exceeded cfl") > 0) then
      level = 1
    end if
  end subroutine classify

  pure logical function any_of(low, phrases) result(hit)
    character(*), intent(in) :: low, phrases(:)
    integer :: i
    hit = .false.
    do i = 1, size(phrases)
      if (index(low, trim(phrases(i))) > 0) hit = .true.
    end do
  end function any_of

  !> Position of a model time written as YYYY-MM-DD_hh:mm:ss, or zero.
  pure integer function find_time(line) result(k)
    character(*), intent(in) :: line
    character(*), parameter :: form = "0000-00-00_00:00:00"
    integer :: i, j
    logical :: ok
    k = 0
    do i = 1, len_trim(line) - 18
      if (line(i + 10:i + 10) /= "_") cycle
      ok = .true.
      do j = 1, 19
        if (form(j:j) == "0") then
          ok = ok .and. verify(line(i + j - 1:i + j - 1), "0123456789") == 0
        else
          ok = ok .and. line(i + j - 1:i + j - 1) == form(j:j)
        end if
      end do
      if (ok) then
        k = i
        return
      end if
    end do
  end function find_time

  !> Collapse key: digit runs become one '#', blank runs become one blank.
  pure function fold(low) result(t)
    character(*), intent(in) :: low
    character(LINE_KEEP) :: t
    character :: c, last
    integer :: i, n
    t = ""
    last = " "
    n = 0
    do i = 1, len_trim(low)
      c = low(i:i)
      if (c >= "0" .and. c <= "9") c = "#"
      if ((c == "#" .or. c == " ") .and. c == last) cycle
      n = n + 1
      t(n:n) = c
      last = c
    end do
  end function fold

  subroutine add_group(s, line, low, f, id, row, now, level, down)
    type(scan_t), intent(inout) :: s
    character(*), intent(in) :: line, low, now
    type(input_t), intent(in) :: f
    integer, intent(in) :: id, row, level
    logical, intent(in) :: down
    character(LINE_KEEP) :: key
    integer :: i, k
    key = fold(low)
    k = 0
    do i = 1, s%n
      if (s%g(i)%key == key) k = i
    end do
    if (k == 0) then
      if (s%n == SC_MAX_GROUPS) then
        s%lost = s%lost + 1
        return
      end if
      s%n = s%n + 1
      k = s%n
      s%g(k)%key = key
      s%g(k)%level = level
      s%g(k)%downstream = down
    end if
    associate (g => s%g(k))
      g%count = g%count + 1
      g%level = max(g%level, level)
      if (g%last_input /= id) g%files = g%files + 1
      g%last_input = id
      if (g%count == 1 .or. earlier(now, g%when)) then
        g%text = line
        g%name = f%name
        g%rank = f%rank
        g%line = row
        g%when = now
      end if
    end associate
  end subroutine add_group

  !> Strictly earlier model time. A missing time never wins.
  pure logical function earlier(a, b)
    character(*), intent(in) :: a, b
    earlier = len_trim(a) > 0 .and. (len_trim(b) == 0 .or. a < b)
  end function earlier

  subroutine write_inputs(pair, top, gaps, out)
    type(sc_pair_t), intent(in) :: pair
    integer, intent(in) :: top
    logical, intent(out) :: gaps(2)
    character(:), allocatable, intent(inout) :: out
    character(12) :: stream
    character(:), allocatable :: gone
    logical :: used, have(0:max(top, 0))
    integer :: run, kind, rank, i, want, n_gone, n_seen
    logical :: seen
    gaps = .false.
    call sc_add(out, "INPUTS")
    do run = 1, 2
      do kind = KIND_ERR, KIND_OUT
        used = .false.
        do i = 1, pair%n
          if (pair%input(i)%kind == kind) used = .true.
        end do
        if (.not. used) cycle
        want = pair%ranks(run)
        if (want == 0) want = top + 1
        stream = merge("rsl.error   ", "rsl.out     ", kind == KIND_ERR)
        gone = ""
        n_gone = 0
        n_seen = 0
        have = .false.
        do i = 1, pair%n
          if (pair%input(i)%run /= run .or. pair%input(i)%kind /= kind) cycle
          if (len_trim(pair%input(i)%state) == 0) have(pair%input(i)%rank) = .true.
        end do
        n_seen = count(have)
        do rank = 0, want - 1
          seen = .false.
          if (rank <= top) seen = have(rank)
          if (.not. seen) then
            n_gone = n_gone + 1
            if (n_gone <= 16) gone = gone // " " // sc_itoa(rank)
            if (n_gone == 17) gone = gone // " ..."
          end if
        end do
        call sc_add(out, "  " // tag(run) // " " // trim(stream) // ": read " // sc_itoa(n_seen) // " of " // &
          sc_itoa(want) // " ranks" // trim(merge(" (count declared)", " (count inferred)", pair%ranks(run) > 0)))
        if (n_gone > 0) gaps(run) = .true.
        if (n_gone > 0) call sc_add(out, "  " // tag(run) // " " // trim(stream) // &
          ": MISSING SHARDS " // sc_itoa(n_gone) // ", ranks" // gone)
        if (top >= want) call sc_add(out, "  " // tag(run) // " " // trim(stream) // &
          ": a listed rank exceeds the declared count in one of the runs")
      end do
    end do
    do i = 1, pair%n
      if (len_trim(pair%input(i)%state) > 0) call sc_add(out, "  " // trim(pair%input(i)%name) // &
        ": listed but not used, " // trim(pair%input(i)%state))
    end do
  end subroutine write_inputs

  subroutine write_settings(nml, state, out)
    type(sc_settings_t), intent(in) :: nml(2)
    character(*), intent(in) :: state(2)
    character(:), allocatable, intent(inout) :: out
    type(sc_change_t), allocatable :: c(:)
    integer :: i, n
    if (any(len_trim(state) > 0)) then
      call sc_add(out, "CHANGED SETTINGS: unavailable, A namelist.input " // said(state(1)) // &
                  ", B namelist.input " // said(state(2)))
      return
    end if
    call sc_nml_diff(nml(1), nml(2), c, n)
    call sc_add(out, "CHANGED SETTINGS: " // sc_itoa(n) // "  [source: namelist.input text of A and B]")
    do i = 1, min(n, 64)
      call sc_add(out, "  " // trim(c(i)%key) // ": " // trim(c(i)%a) // at("A", c(i)%line_a) // &
                  " -> " // trim(c(i)%b) // at("B", c(i)%line_b))
    end do
    if (n > 64) call sc_add(out, "  " // sc_itoa(n - 64) // " further changes not shown")
    if (nml(1)%unparsed + nml(2)%unparsed > 0) call sc_add(out, "  INCOMPLETE: " // &
      sc_itoa(nml(1)%unparsed + nml(2)%unparsed) // " namelist lines were outside the supported subset")
  end subroutine write_settings

  pure function said(state) result(t)
    character(*), intent(in) :: state
    character(:), allocatable :: t
    t = trim(state)
    if (len(t) == 0) t = "read"
  end function said

  pure function at(run, line) result(t)
    character(*), intent(in) :: run
    integer, intent(in) :: line
    character(:), allocatable :: t
    t = ""
    if (line > 0) t = " [" // run // "/namelist.input:" // sc_itoa(line) // "]"
  end function at

  !> Compare the first error of each file. Order across files needs model
  !> times, because separate rank logs share no line numbering.
  subroutine write_first(run, s, gaps, out)
    integer, intent(in) :: run
    type(scan_t), intent(in) :: s
    logical, intent(in) :: gaps
    character(:), allocatable, intent(inout) :: out
    integer :: i, k
    logical :: certain
    if (s%n_first == 0) then
      call sc_add(out, "FIRST OBSERVED ERROR " // tag(run) // ": none recognized in the files read")
      return
    end if
    k = 1
    do i = 2, s%n_first
      if (earlier(s%first(i)%when, s%first(k)%when)) k = i
    end do
    certain = .true.
    do i = 1, s%n_first
      if (i == k) cycle
      if (s%first(i)%rank == s%first(k)%rank .and. s%first(i)%key == s%first(k)%key) cycle
      if (.not. earlier(s%first(k)%when, s%first(i)%when) .or. len_trim(s%first(i)%when) == 0) certain = .false.
    end do
    associate (f => s%first(k))
      call sc_add(out, "FIRST OBSERVED ERROR " // tag(run) // ": rank " // sc_itoa(f%rank) // ", " // &
                  trim(f%name) // ":" // sc_itoa(f%line) // time_text(f%when))
      call sc_add(out, "  " // trim(adjustl(f%text)))
      if (len_trim(f%message) > 0) call sc_add(out, "  " // trim(adjustl(f%message)))
      if (f%rank > 0) call sc_add(out, "  This is not rank 0. Reading only rank 0 could miss it.")
      if (certain) then
        call sc_add(out, "  Order: earliest among the files read, by last model time printed.")
      else
        call sc_add(out, "  Order: NOT ESTABLISHED. Another file has an error with an equal or missing model time.")
      end if
      if (gaps) call sc_add(out, "  Some shards were not read. They could hold an earlier error.")
      call sc_add(out, "  First observed does not mean root cause. An earlier fault may have printed nothing.")
    end associate
  end subroutine write_first

  pure function time_text(when) result(t)
    character(*), intent(in) :: when
    character(:), allocatable :: t
    t = ", no model time seen"
    if (len_trim(when) > 0) t = ", model time " // when
  end function time_text

  subroutine write_groups(run, s, max_shown, out)
    integer, intent(in) :: run, max_shown
    type(scan_t), intent(in) :: s(2)
    character(:), allocatable, intent(inout) :: out
    integer :: order(SC_MAX_GROUPS), i, j, k, n
    character(:), allocatable :: line
    n = s(run)%n
    do i = 1, n
      k = i
      j = i - 1
      do while (j >= 1)
        if (.not. ahead(s(run)%g(i), s(run)%g(order(j)))) exit
        order(j + 1) = order(j)
        j = j - 1
        k = j + 1
      end do
      order(k) = i
    end do
    call sc_add(out, "RANKED DIAGNOSTICS " // tag(run) // ": " // sc_itoa(n) // " distinct messages")
    do i = 1, min(n, max_shown)
      associate (g => s(run)%g(order(i)))
        line = "  " // sc_itoa(i) // ". " // trim(LEVEL(g%level))
        if (g%downstream) line = line // " (downstream)"
        line = line // " " // trim(g%name) // ":" // sc_itoa(g%line) // " x" // sc_itoa(g%count) // &
               " in " // sc_itoa(g%files) // " files"
        if (any(s(3 - run)%g(:s(3 - run)%n)%key == g%key)) line = line // ", also in " // tag(3 - run)
        call sc_add(out, line)
        call sc_add(out, "     " // trim(adjustl(g%text)))
      end associate
    end do
    if (n > max_shown) call sc_add(out, "  " // sc_itoa(n - max_shown) // " further messages not shown")
    if (s(run)%lost > 0) call sc_add(out, "  INCOMPLETE: " // sc_itoa(s(run)%lost) // &
      " lines beyond the limit of " // sc_itoa(SC_MAX_GROUPS) // " distinct messages")
    if (s(run)%cut_lines > 0) call sc_add(out, "  NOTE: " // sc_itoa(s(run)%cut_lines) // &
      " lines were cut at " // sc_itoa(LINE_KEEP) // " bytes")
  end subroutine write_groups

  !> Direct before downstream, then severity, then model time. Ties keep the
  !> fixed reading order.
  pure logical function ahead(a, b)
    type(group_t), intent(in) :: a, b
    integer :: pa, pb
    pa = merge(1, 0, a%level >= 2) * 2 + merge(0, 1, a%downstream)
    pb = merge(1, 0, b%level >= 2) * 2 + merge(0, 1, b%downstream)
    if (pa /= pb) then
      ahead = pa > pb
    else if (a%level /= b%level) then
      ahead = a%level > b%level
    else
      ahead = earlier(a%when, b%when)
    end if
  end function ahead

  subroutine write_fields(pair, out)
    type(sc_pair_t), intent(in) :: pair
    character(:), allocatable, intent(inout) :: out
    integer :: i
    call sc_add(out, "FIELD DATA: unavailable. This program does not read model fields.")
    do i = 1, pair%n
      if (pair%input(i)%kind == KIND_FIELD) &
        call sc_add(out, "  " // trim(pair%input(i)%name) // ": listed, not opened")
    end do
  end subroutine write_fields

end module sc_compare
