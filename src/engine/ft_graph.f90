!> Pure standard Fortran 2018 Ontology & Knowledge Graph Context Engine:
!>   - Typed property-graph triples (subject, predicate, object, source_ref)
!>   - Compressed Sparse Row (CSR) adjacency index for fast k-hop BFS traversal
!>   - Pure-Fortran .f90 source auto-indexer extracting modules, USE dependencies,
!>     derived types, subroutines, and functions with file:line provenance
!>   - Graph-guided semantic neighborhood injection for zero-rot context engineering
module ft_graph
  use, intrinsic :: iso_fortran_env, only: output_unit, iostat_end, iostat_eor
  use ft_kinds, only: int32, int64, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_IO, FT_ERR_LIMIT, FT_ERR_FORMAT
  use ft_eval, only: ft_json_escape
  implicit none
  private

  public :: FT_KG_MAX_NODES, FT_KG_MAX_EDGES
  public :: ft_kg_node_t, ft_kg_edge_t, ft_kg_t
  public :: ft_kg_init, ft_kg_free, ft_kg_add_node, ft_kg_add_triple, &
            ft_kg_build_csr, ft_kg_index_fortran_file, ft_kg_load_tsv, &
            ft_kg_query_context, ft_kg_print_summary, ft_kg_format_json

  integer, parameter :: FT_KG_MAX_NODES = 2048
  integer, parameter :: FT_KG_MAX_EDGES = 8192

  integer, parameter :: max_record = 10000, max_statement = 65536

  type :: ft_kg_node_t
    character(len=:), allocatable :: id
    character(len=:), allocatable :: kind   ! module, subroutine, function, type, entity
    character(len=:), allocatable :: source ! file:line provenance
  end type ft_kg_node_t

  type :: ft_kg_edge_t
    integer :: src = 0
    integer :: dst = 0
    character(len=:), allocatable :: predicate
    character(len=:), allocatable :: source_ref
  end type ft_kg_edge_t

  !> Knowledge graph with CSR forward & reverse adjacency arrays for instant k-hop BFS.
  type :: ft_kg_t
    integer :: n_nodes = 0
    integer :: n_edges = 0
    logical :: csr_ready = .false.
    type(ft_kg_node_t), allocatable :: nodes(:)
    type(ft_kg_edge_t), allocatable :: edges(:)
    integer, allocatable :: row_ptr(:)     ! size n_nodes + 1 (undirected CSR for BFS)
    integer, allocatable :: col_edge(:)    ! edge index in edges(:)
    integer, allocatable :: col_nbr(:)     ! neighbor node index
  end type ft_kg_t

contains

  pure function to_lower(s) result(out)
    character(len=*), intent(in) :: s
    character(len=len(s)) :: out
    integer :: i, c
    do i = 1, len(s)
      c = iachar(s(i:i))
      if (c >= 65 .and. c <= 90) then
        out(i:i) = achar(c + 32)
      else
        out(i:i) = s(i:i)
      end if
    end do
  end function to_lower

  pure logical function is_ident_char(ch)
    character(len=1), intent(in) :: ch
    is_ident_char = ((ch >= 'a' .and. ch <= 'z') .or. (ch >= 'A' .and. ch <= 'Z') .or. &
                     (ch >= '0' .and. ch <= '9') .or. ch == '_')
  end function is_ident_char

  subroutine ft_kg_init(kg)
    type(ft_kg_t), intent(out) :: kg
    kg%n_nodes = 0
    kg%n_edges = 0
    kg%csr_ready = .false.
    allocate (kg%nodes(FT_KG_MAX_NODES))
    allocate (kg%edges(FT_KG_MAX_EDGES))
  end subroutine ft_kg_init

  subroutine ft_kg_free(kg)
    type(ft_kg_t), intent(inout) :: kg
    kg%n_nodes = 0
    kg%n_edges = 0
    kg%csr_ready = .false.
    if (allocated(kg%nodes)) deallocate (kg%nodes)
    if (allocated(kg%edges)) deallocate (kg%edges)
    if (allocated(kg%row_ptr)) deallocate (kg%row_ptr)
    if (allocated(kg%col_edge)) deallocate (kg%col_edge)
    if (allocated(kg%col_nbr)) deallocate (kg%col_nbr)
  end subroutine ft_kg_free

  subroutine ft_kg_add_node(kg, id, kind, source, node_idx)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: id, kind, source
    integer, intent(out) :: node_idx
    character(len=:), allocatable :: lid
    integer :: i

    if (.not. allocated(kg%nodes)) call ft_kg_init(kg)
    lid = to_lower(trim(id))
    do i = 1, kg%n_nodes
      if (to_lower(kg%nodes(i)%id) == lid) then
        if (kg%nodes(i)%kind == "entity" .and. trim(kind) /= "entity") then
          kg%nodes(i)%kind = trim(kind)
        end if
        if (len_trim(kg%nodes(i)%source) == 0 .and. len_trim(source) > 0) then
          kg%nodes(i)%source = trim(source)
        end if
        node_idx = i
        return
      end if
    end do

    if (kg%n_nodes >= FT_KG_MAX_NODES) then
      node_idx = 0
      return
    end if
    kg%n_nodes = kg%n_nodes + 1
    node_idx = kg%n_nodes
    kg%nodes(node_idx)%id = trim(id)
    kg%nodes(node_idx)%kind = trim(kind)
    kg%nodes(node_idx)%source = trim(source)
    kg%csr_ready = .false.
  end subroutine ft_kg_add_node

  subroutine ft_kg_add_triple(kg, subj, subj_kind, pred, obj, obj_kind, source_ref, full)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: subj, subj_kind, pred, obj, obj_kind, source_ref
    logical, optional, intent(out) :: full
    integer :: u, v, i

    if (present(full)) full = .false.
    if (len_trim(subj) == 0 .or. len_trim(pred) == 0 .or. len_trim(obj) == 0) return
    call ft_kg_add_node(kg, subj, subj_kind, source_ref, u)
    call ft_kg_add_node(kg, obj, obj_kind, "", v)
    if (u == 0 .or. v == 0) then
      if (present(full)) full = .true.
      return
    end if

    ! Deduplicate identical (u, pred, v)
    do i = 1, kg%n_edges
      if (kg%edges(i)%src == u .and. kg%edges(i)%dst == v .and. &
          kg%edges(i)%predicate == trim(pred)) return
    end do
    if (kg%n_edges >= FT_KG_MAX_EDGES) then
      if (present(full)) full = .true.
      return
    end if

    kg%n_edges = kg%n_edges + 1
    kg%edges(kg%n_edges)%src = u
    kg%edges(kg%n_edges)%dst = v
    kg%edges(kg%n_edges)%predicate = trim(pred)
    kg%edges(kg%n_edges)%source_ref = trim(source_ref)
    kg%csr_ready = .false.
  end subroutine ft_kg_add_triple

  !> Build undirected Compressed Sparse Row (CSR) adjacency arrays for O(V+E) k-hop BFS.
  subroutine ft_kg_build_csr(kg)
    type(ft_kg_t), intent(inout) :: kg
    integer, allocatable :: deg(:), cursor(:)
    integer :: i, u, v, p

    if (allocated(kg%row_ptr)) deallocate (kg%row_ptr)
    if (allocated(kg%col_edge)) deallocate (kg%col_edge)
    if (allocated(kg%col_nbr)) deallocate (kg%col_nbr)

    allocate (kg%row_ptr(kg%n_nodes + 1))
    allocate (deg(max(1, kg%n_nodes)), cursor(max(1, kg%n_nodes)))
    deg = 0
    do i = 1, kg%n_edges
      u = kg%edges(i)%src; v = kg%edges(i)%dst
      deg(u) = deg(u) + 1
      if (v /= u) deg(v) = deg(v) + 1
    end do

    kg%row_ptr(1) = 1
    do i = 1, kg%n_nodes
      kg%row_ptr(i + 1) = kg%row_ptr(i) + deg(i)
      cursor(i) = kg%row_ptr(i)
    end do

    allocate (kg%col_edge(max(1, kg%row_ptr(kg%n_nodes + 1) - 1)))
    allocate (kg%col_nbr(max(1, kg%row_ptr(kg%n_nodes + 1) - 1)))
    do i = 1, kg%n_edges
      u = kg%edges(i)%src; v = kg%edges(i)%dst
      p = cursor(u); kg%col_edge(p) = i; kg%col_nbr(p) = v; cursor(u) = p + 1
      if (v /= u) then
        p = cursor(v); kg%col_edge(p) = i; kg%col_nbr(p) = u; cursor(v) = p + 1
      end if
    end do

    deallocate (deg, cursor)
    kg%csr_ready = .true.
  end subroutine ft_kg_build_csr

  pure subroutine next_ident(line, start_pos, ident)
    character(len=*), intent(in) :: line
    integer, intent(in) :: start_pos
    character(len=:), allocatable, intent(out) :: ident
    integer :: i, j, n

    ident = ""
    n = len(line)
    i = start_pos
    do while (i <= n)
      if (is_ident_char(line(i:i))) exit
      i = i + 1
    end do
    if (i > n) return
    j = i
    do while (j <= n)
      if (.not. is_ident_char(line(j:j))) exit
      j = j + 1
    end do
    ident = line(i:j - 1)
  end subroutine next_ident

  !> Split the module name from any import list. INTRINSIC has special meaning only in
  !> the optional module nature between the comma after USE and the ::.
  pure subroutine use_module_name(line, name, suffix)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: name
    character(len=:), allocatable :: rest
    integer :: sep

    character(:), allocatable, intent(out) :: suffix

    name = ""
    suffix = ""
    rest = adjustl(line(4:))
    if (index(rest, ",") == 1) then
      sep = index(rest, "::")
      if (sep == 0) return
      if (to_lower(adjustl(rest(2:sep - 1))) /= "non_intrinsic") return
      rest = adjustl(rest(sep + 2:))
    else if (index(rest, "::") == 1) then
      rest = adjustl(rest(3:))
    end if
    if (len_trim(rest) == 0) return
    ! A missing name must not turn a later ONLY or rename into a module.
    if (index("abcdefghijklmnopqrstuvwxyz", to_lower(rest(1:1))) == 0) return
    call next_ident(rest, 1, name)
    suffix = trim(adjustl(rest(len(name)+1:)))
  end subroutine use_module_name

  pure logical function simple_name(s)
    character(*), intent(in) :: s
    integer :: i
    simple_name = .false.
    if (len(s) < 1 .or. len(s) > 63) return
    if (index("abcdefghijklmnopqrstuvwxyz", s(:1)) == 0) return
    do i = 2, len(s)
      if (.not. is_ident_char(s(i:i))) return
    end do
    simple_name = .true.
  end function

  ! Only plain names and name-to-name renames. Do not guess operator bindings.
  subroutine add_imports(kg, owner, provider, suffix, prov, full)
    type(ft_kg_t), intent(inout) :: kg
    character(*), intent(in) :: owner, provider, suffix, prov
    logical, intent(inout) :: full
    character(:), allocatable :: item, local, remote, list
    integer :: pos, stop_at, arrow

    if (index(suffix, ",") /= 1) return
    list = to_lower(trim(adjustl(suffix(2:))))
    if (.not. starts_word(list, "only")) return
    pos = index(list, ":")
    if (pos < 5) return
    if (list(:pos-1) /= "only") return
    do while (pos < len(list))
      pos = pos + 1
      stop_at = index(list(pos:), ",") + pos - 1
      if (stop_at < pos) stop_at = len(list) + 1
      item = trim(adjustl(list(pos:stop_at-1)))
      pos = stop_at
      arrow = index(item, "=>")
      if (arrow > 0) then
        local = trim(item(:arrow-1))
        remote = trim(adjustl(item(arrow+2:)))
      else
        local = item
        remote = item
      end if
      if (.not. simple_name(local) .or. .not. simple_name(remote)) cycle
      call ft_kg_add_triple(kg, owner // "::" // local, "symbol", "imports", &
                            provider // "::" // remote, "symbol", prov, full)
      if (full) return
    end do
  end subroutine add_imports

  ! One extra character distinguishes an exact fit from silent record truncation.
  subroutine graph_record(u, raw, n, eof, status)
    integer, intent(in) :: u
    character(len=max_record + 1), intent(out) :: raw
    integer, intent(out) :: n
    logical, intent(out) :: eof
    type(ft_status_t), intent(out) :: status
    integer :: ios

    read (u, '(a)', advance="no", size=n, iostat=ios) raw
    eof = ios == iostat_end .and. n == 0
    status = ft_status_ok()
    if (ios == 0) then
      status = ft_status_err(FT_ERR_LIMIT, "graph input line exceeds 10000 characters")
    else if (ios /= iostat_eor .and. ios /= iostat_end) then
      status = ft_status_err(FT_ERR_IO, "cannot read graph input")
    end if
  end subroutine graph_record

  ! Match a free-form keyword at a word boundary, including the last word.
  pure logical function starts_word(text, word)
    character(len=*), intent(in) :: text, word
    integer :: n

    n = len(word)
    starts_word = index(text, word) == 1
    if (starts_word .and. len(text) > n) starts_word = .not. is_ident_char(text(n + 1:n + 1))
  end function starts_word

  ! Locate a procedure keyword after optional prefixes. Do not match a suffix
  ! of another identifier, or a keyword in an assignment or argument list.
  pure integer function procedure_keyword(text, word) result(pos)
    character(len=*), intent(in) :: text, word
    integer :: i, depth

    pos = 0
    depth = 0
    do i = 1, len(text) - len(word)
      select case (text(i:i))
      case ("(")
        depth = depth + 1
      case (")")
        depth = depth - 1
      case ("=", ":", "%")
        if (depth == 0) return
      case default
        if (depth /= 0) cycle
        if (i > 1) then
          if (text(i - 1:i - 1) /= " ") cycle
        end if
        if (text(i:i + len(word)) == word // " ") then
          pos = i
          return
        end if
      end select
    end do
  end function procedure_keyword

  !> Scan free-form source, retaining the first physical line of each statement.
  !> Literal contents are masked before matching declarations. No preprocessing.
  subroutine ft_kg_index_fortran_file(kg, path, status, statement_count, imports)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer(int64), optional, intent(out) :: statement_count
    logical, optional, intent(in) :: imports
    integer :: u, ios, i, j, n, used, interface_depth
    integer(int64) :: lno, first_line
    character(len=max_record + 1) :: raw
    character(len=:), allocatable :: statement, cur_mod, owner_kind
    character :: quote, ch
    logical :: eof, continued, include_imports, in_use_block

    include_imports = .false.
    if (present(imports)) include_imports = imports
    in_use_block = .false.

    if (present(statement_count)) statement_count = 0
    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open Fortran file for KG indexing: " // trim(path))
      return
    end if

    allocate (character(len=max_statement) :: statement)
    interface_depth = 0
    owner_kind = "module"
    cur_mod = trim(path)
    lno = 0
    used = 0
    quote = " "
    continued = .false.
    records: do
      call graph_record(u, raw, n, eof, status)
      if (.not. ft_is_ok(status) .or. eof) exit
      lno = lno + 1
      do i = 1, n
        if (raw(i:i) == achar(9)) raw(i:i) = " "
      end do
      n = len_trim(raw(:n))
      i = verify(raw(:n), " ")
      if (i == 0) cycle
      if (raw(i:i) == "!") cycle
      if (continued) then
        if (raw(i:i) == "&") then
          i = i + 1
        else if (quote /= " ") then
          status = ft_status_err(FT_ERR_FORMAT, "missing & before continued character literal")
          exit
        else
          ! Without a leading &, indentation can separate two tokens.
          i = 1
        end if
      end if
      continued = .false.
      do while (i <= n)
        ch = raw(i:i)
        i = i + 1
        if (ch == "&") then
          ! Inside a literal the ampersand must end the physical line.
          if (i > n) then
            continued = .true.
          else if (quote == " ") then
            j = verify(raw(i:n), " ")
            if (j > 0) continued = raw(i + j - 1:i + j - 1) == "!"
          end if
          if (continued) cycle records
        end if
        if (quote /= " ") then
          if (ch == quote) then
            quote = " "
            if (i <= n) then
              if (raw(i:i) == ch) then
                quote = ch
                i = i + 1
              end if
            end if
          end if
          ch = " "
        else if (ch == "!") then
          exit
        else if (ch == ";") then
          call emit_statement()
          if (.not. ft_is_ok(status)) exit records
          cycle
        else if (ch == "'" .or. ch == '"') then
          quote = ch
          ch = " "
        end if
        if (used == 0) first_line = lno
        if (used == max_statement) then
          status = ft_status_err(FT_ERR_LIMIT, "graph statement exceeds 65536 characters")
          exit records
        end if
        used = used + 1
        statement(used:used) = ch
      end do
      if (quote /= " ") then
        status = ft_status_err(FT_ERR_FORMAT, "unterminated character literal in graph source")
        exit
      end if
      call emit_statement()
      if (.not. ft_is_ok(status)) exit
    end do records
    close (u)
    if (ft_is_ok(status) .and. interface_depth > 0) status = ft_status_err(FT_ERR_FORMAT, "unfinished Fortran interface")
    if (ft_is_ok(status) .and. continued) status = ft_status_err(FT_ERR_FORMAT, "unfinished Fortran continuation")

  contains

    subroutine emit_statement()
      character(len=:), allocatable :: s, sl, nm, prov, tail, parent, ancestor, pred, kind
      character(len=24) :: lnum
      integer :: p, p_col, sub_pos, fun_pos
      logical :: full

      s = trim(adjustl(statement(:used)))
      used = 0
      if (len(s) == 0) return
      if (present(statement_count)) statement_count = statement_count + 1
      ! A free-form statement label is separated by a blank.
      p = verify(s, "0123456789")
      if (p > 1 .and. p <= 6) then
        if (s(p:p) == " ") s = adjustl(s(p:))
      end if
      sl = to_lower(trim(s))
      ! Only the leading USE block belongs unambiguously to this owner.
      if (.not. starts_word(sl, "use")) in_use_block = .false.
      write (lnum, '(i0)') first_line
      prov = trim(path) // ":" // trim(lnum)
      full = .false.
      ! Keep interface prototypes distinct from executable definitions.
      ! END and INTERFACE may be written together or with multiple spaces.
      tail = ""
      if (starts_word(sl, "end")) tail = adjustl(sl(4:))
      if (starts_word(sl, "endinterface") .or. starts_word(tail, "interface")) then
        interface_depth = max(0, interface_depth - 1)
        return
      end if
      if (starts_word(sl, "end")) return
      if (starts_word(sl, "abstract")) then
        if (trim(adjustl(sl(9:))) == "interface") then
          interface_depth = interface_depth + 1
          return
        end if
      end if
      if (starts_word(sl, "interface")) then
        tail = adjustl(sl(10:))
        if (len_trim(tail) == 0) then
          interface_depth = interface_depth + 1
        else if (index("abcdefghijklmnopqrstuvwxyz", tail(1:1)) > 0) then
          interface_depth = interface_depth + 1
        end if
        return
      end if

      sub_pos = procedure_keyword(sl, "subroutine")
      fun_pos = procedure_keyword(sl, "function")
      if (starts_word(sl, "submodule")) then
        tail = adjustl(sl(10:))
        p = index(tail, ")")
        if (index(tail, "(") /= 1 .or. p <= 2) return
        call next_ident(tail, p + 1, nm)
        tail = tail(2:p - 1)
        call next_ident(tail, 1, ancestor)
        if (len(nm) == 0 .or. len(ancestor) == 0) return
        cur_mod = ancestor // ":" // nm
        owner_kind = "submodule"
        p = index(tail, ":")
        if (p > 0) then
          call next_ident(tail, p + 1, parent)
          if (len(parent) == 0) return
          call ft_kg_add_triple(kg, cur_mod, owner_kind, "extends", ancestor // ":" // parent, "submodule", prov, full)
        else
          call ft_kg_add_triple(kg, cur_mod, owner_kind, "extends", ancestor, "module", prov, full)
        end if
      else if (index(sl, "module ") == 1 .and. sub_pos == 0 .and. fun_pos == 0) then
        tail = trim(adjustl(sl(8:)))
        if (starts_word(tail, "procedure") .and. tail /= "procedure") then
          if (interface_depth == 0 .and. owner_kind == "submodule") then
            call next_ident(tail, 10, nm)
            call ft_kg_add_triple(kg, cur_mod, owner_kind, "implements", nm, "entity", prov, full)
          end if
        else
          call next_ident(s, 8, nm)
          if (len(nm) > 0) then
            cur_mod = nm
            owner_kind = "module"
            in_use_block = interface_depth == 0
            call ft_kg_add_node(kg, cur_mod, owner_kind, prov, p)
            full = p == 0
          end if
        end if
      else if (index(sl, "program ") == 1) then
        call next_ident(s, 9, nm)
        if (len(nm) > 0) then
          cur_mod = nm
          owner_kind = "program"
          in_use_block = interface_depth == 0
          call ft_kg_add_node(kg, cur_mod, owner_kind, prov, p)
          full = p == 0
        end if
      else if (index(sl, "use ") == 1 .or. index(sl, "use,") == 1 .or. index(sl, "use::") == 1) then
        call use_module_name(s, nm, tail)
        if (len(nm) > 0) then
          call ft_kg_add_triple(kg, cur_mod, owner_kind, "uses", nm, "module", prov, full)
          if (include_imports .and. in_use_block .and. .not. full) call add_imports(kg, cur_mod, nm, tail, prov, full)
        end if
      else if (index(sl, "type ") == 1 .or. index(sl, "type,") == 1 .or. index(sl, "type::") == 1) then
        p_col = index(s, "::")
        if (p_col > 0) then
          call next_ident(s, p_col + 2, nm)
          if (len(nm) > 0) then
            call ft_kg_add_triple(kg, cur_mod, owner_kind, "defines_type", nm, "type", prov, full)
          end if
        end if
      else if (sub_pos > 0 .or. fun_pos > 0) then
        if (sub_pos > 0 .and. (fun_pos == 0 .or. sub_pos < fun_pos)) then
          kind = "subroutine"
          p = sub_pos
        else
          kind = "function"
          p = fun_pos
        end if
        call next_ident(s, p + len(kind) + 1, nm)
        pred = "defines_" // kind
        if (interface_depth > 0) pred = "declares"
        call ft_kg_add_triple(kg, cur_mod, owner_kind, pred, nm, kind, prov, full)
      end if
      if (full) status = ft_status_err(FT_ERR_LIMIT, "graph node or edge capacity exceeded")
    end subroutine emit_statement
  end subroutine ft_kg_index_fortran_file

  !> Load arbitrary TSV ontology triples (subject<TAB>predicate<TAB>object[<TAB>source]).
  subroutine ft_kg_load_tsv(kg, path, status)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, p1, p2, p3, n
    logical :: eof, full
    character(len=max_record + 1) :: raw
    character(len=:), allocatable :: s, s1, s2, s3, s4

    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open TSV ontology file: " // trim(path))
      return
    end if
    do
      call graph_record(u, raw, n, eof, status)
      if (.not. ft_is_ok(status) .or. eof) exit
      s = trim(raw(:n))
      do while (len(s) > 0)
        if (s(len(s):len(s)) == char(13)) then
          s = trim(s(1:len(s) - 1))
        else
          exit
        end if
      end do
      if (len(s) == 0) cycle
      if (s(1:1) == '#') cycle
      p1 = index(s, char(9)); if (p1 <= 1) cycle
      p2 = index(s(p1 + 1:), char(9)); if (p2 <= 1) cycle
      p2 = p1 + p2
      p3 = index(s(p2 + 1:), char(9))
      s1 = trim(s(1:p1 - 1))
      s2 = trim(s(p1 + 1:p2 - 1))
      if (p3 > 0) then
        p3 = p2 + p3
        s3 = trim(s(p2 + 1:p3 - 1))
        s4 = trim(s(p3 + 1:))
      else
        s3 = trim(s(p2 + 1:))
        s4 = trim(path)
      end if
      call ft_kg_add_triple(kg, s1, "entity", s2, s3, "entity", s4, full)
      if (full) then
        status = ft_status_err(FT_ERR_LIMIT, "graph node or edge capacity exceeded")
        exit
      end if
    end do
    close (u)
  end subroutine ft_kg_load_tsv

  !> Graph-guided k-hop BFS retrieval over CSR adjacency arrays.
  !> Returns a compact provenance-cited neighborhood block ready for prompt injection.
  subroutine ft_kg_query_context(kg, query, max_hops, max_chars, out_ctx, n_matched_edges, whole_ids, seed_terms)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: query
    integer, intent(in) :: max_hops, max_chars
    character(len=:), allocatable, intent(out) :: out_ctx
    integer, intent(out) :: n_matched_edges
    logical, optional, intent(in) :: whole_ids
    character(:), allocatable, optional, intent(out) :: seed_terms
    logical :: exact, found
    integer :: depth, direct
    integer, allocatable :: dist(:), q(:), edge_seen(:)
    integer :: qh, qt, i, u, v, k, ei, hops_lim, char_lim
    character(len=:), allocatable :: ql, line_s

    if (.not. kg%csr_ready) call ft_kg_build_csr(kg)
    hops_lim = max(1, min(max_hops, 3))
    char_lim = max(128, max_chars)
    n_matched_edges = 0
    if (present(seed_terms)) seed_terms = ""
    out_ctx = ""
    if (kg%n_nodes == 0) return

    allocate (dist(kg%n_nodes), q(kg%n_nodes), edge_seen(max(1, kg%n_edges)))
    dist = -1
    edge_seen = 0
    qh = 1; qt = 0
    ql = to_lower(trim(query))
    if (len(ql) == 0) then
      deallocate (dist, q, edge_seen)
      return
    end if

    exact = .false.
    if (present(whole_ids)) exact = whole_ids
    direct = 0
    if (exact) then
      do i = 1, len(ql)
        if (.not. is_ident_char(ql(i:i))) ql(i:i) = " "
      end do
      ql = " "//ql//" "
    else
      ! Start ft_model_load at its definition. A shorter module name such as
      ! ft_model otherwise fills the first results with unrelated dependencies.
      do i = 1, kg%n_nodes
        if (kg%row_ptr(i) == kg%row_ptr(i + 1)) cycle
        if (to_lower(kg%nodes(i)%id) == ql) then
          direct = i
          exit
        end if
      end do
    end if
    do i = 1, kg%n_nodes
      if (direct /= 0) then
        found = i == direct
      else if (exact) then
        found = index(ql," "//to_lower(kg%nodes(i)%id)//" ") > 0
      else
        found = index(ql,to_lower(kg%nodes(i)%id)) > 0 .or. index(to_lower(kg%nodes(i)%id),ql) > 0
      end if
      if (found) then
        if (present(seed_terms)) seed_terms = seed_terms//" "//kg%nodes(i)%id
        dist(i) = 0
        qt = qt + 1
        q(qt) = i
      end if
    end do

    do while (qh <= qt)
      u = q(qh); qh = qh + 1
      if (dist(u) >= hops_lim) cycle
      do k = kg%row_ptr(u), kg%row_ptr(u + 1) - 1
        ei = kg%col_edge(k)
        v = kg%col_nbr(k)
        if (edge_seen(ei) == 0) edge_seen(ei) = dist(u)+1
        if (dist(v) < 0) then
          dist(v) = dist(u) + 1
          qt = qt + 1
          q(qt) = v
        end if
      end do
    end do

    out_ctx = "[CSR Ontology Neighborhood: " // trim(query) // "]"
    ! Keep direct matches ahead of neighbors under a tight prompt budget.
    do depth = 1, hops_lim
      do i = 1, kg%n_edges
        if (edge_seen(i) /= depth) cycle
        u = kg%edges(i)%src; v = kg%edges(i)%dst
        line_s = new_line('a') // "- (" // kg%nodes(u)%id // " :" // kg%nodes(u)%kind // ") --" // &
                 kg%edges(i)%predicate // "--> (" // kg%nodes(v)%id // " :" // kg%nodes(v)%kind // ")"
        if (len_trim(kg%edges(i)%source_ref) > 0) then
          line_s = line_s // " [" // kg%edges(i)%source_ref // "]"
        end if
        if (len(out_ctx) + len(line_s) > char_lim) cycle
        out_ctx = out_ctx // line_s
        n_matched_edges = n_matched_edges + 1
      end do
    end do

    deallocate (dist, q, edge_seen)
  end subroutine ft_kg_query_context

  subroutine ft_kg_print_summary(kg, unit)
    type(ft_kg_t), intent(in) :: kg
    integer, intent(in), optional :: unit
    integer :: u

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER CSR ONTOLOGY & KNOWLEDGE GRAPH ENGINE (PURE FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,i0,a,i0,a,l1)') "  graph          nodes=", kg%n_nodes, &
      "   triples=", kg%n_edges, "   csr_indexed=", kg%csr_ready
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_kg_print_summary

  pure function ft_kg_format_json(kg, query, n_matched) result(out)
    type(ft_kg_t), intent(in) :: kg
    character(len=*), intent(in) :: query
    integer, intent(in) :: n_matched
    character(len=:), allocatable :: out
    character(len=16) :: sn, se, sm

    write (sn, '(i0)') kg%n_nodes
    write (se, '(i0)') kg%n_edges
    write (sm, '(i0)') n_matched
    out = '{"nodes":' // trim(sn) // ',"triples":' // trim(se) // &
          ',"query":"' // ft_json_escape(query) // '","matched_triples":' // trim(sm) // '}'
  end function ft_kg_format_json

end module ft_graph
