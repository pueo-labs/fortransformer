!> Pure standard Fortran 2018 Ontology & Knowledge Graph Context Engine:
!>   - Typed property-graph triples (subject, predicate, object, source_ref)
!>   - Compressed Sparse Row (CSR) adjacency index for fast k-hop BFS traversal
!>   - Pure-Fortran .f90 source auto-indexer extracting modules, USE dependencies,
!>     derived types, subroutines, and functions with file:line provenance
!>   - Graph-guided semantic neighborhood injection for zero-rot context engineering
module ft_graph
  use, intrinsic :: iso_fortran_env, only: output_unit, iostat_end
  use ft_kinds, only: int32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_IO, FT_ERR_LIMIT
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

  subroutine ft_kg_add_triple(kg, subj, subj_kind, pred, obj, obj_kind, source_ref)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: subj, subj_kind, pred, obj, obj_kind, source_ref
    integer :: u, v, i

    if (len_trim(subj) == 0 .or. len_trim(pred) == 0 .or. len_trim(obj) == 0) return
    call ft_kg_add_node(kg, subj, subj_kind, source_ref, u)
    call ft_kg_add_node(kg, obj, obj_kind, "", v)
    if (u == 0 .or. v == 0) return

    ! Deduplicate identical (u, pred, v)
    do i = 1, kg%n_edges
      if (kg%edges(i)%src == u .and. kg%edges(i)%dst == v .and. &
          kg%edges(i)%predicate == trim(pred)) return
    end do
    if (kg%n_edges >= FT_KG_MAX_EDGES) return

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

  !> Index the module name only. INTRINSIC has special meaning only in
  !> the optional module nature between the comma after USE and the ::.
  pure subroutine use_module_name(line, name)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: name
    character(len=:), allocatable :: rest
    integer :: sep

    name = ""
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
  end subroutine use_module_name

  !> Parse a standard Fortran .f90 file into typed ontology triples:
  !>   (module, uses, dep_module), (module, defines_type, T),
  !>   (module, defines_subroutine, S), (module, defines_function, F).
  subroutine ft_kg_index_fortran_file(kg, path, status)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, lno, p, p_col, p_bang
    character(len=512) :: raw
    character(len=16) :: lnum
    character(len=:), allocatable :: s, sl, cur_mod, nm, prov

    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open Fortran file for KG indexing: " // trim(path))
      return
    end if

    cur_mod = trim(path)
    lno = 0
    do
      read (u, '(a)', iostat=ios) raw
      if (ios == iostat_end) exit
      if (ios /= 0) exit
      lno = lno + 1
      s = trim(adjustl(raw))
      p_bang = index(s, '!')
      if (p_bang > 0) s = trim(s(1:p_bang - 1))
      if (len(s) == 0) cycle
      sl = to_lower(s)
      write (lnum, '(i0)') lno
      prov = trim(path) // ":" // trim(lnum)

      if (index(sl, "module ") == 1 .and. index(sl, "module procedure") /= 1) then
        call next_ident(s, 8, nm)
        if (len(nm) > 0) then
          cur_mod = nm
          call ft_kg_add_node(kg, cur_mod, "module", prov, p)
        end if
      else if (index(sl, "program ") == 1) then
        call next_ident(s, 9, nm)
        if (len(nm) > 0) then
          cur_mod = nm
          call ft_kg_add_node(kg, cur_mod, "program", prov, p)
        end if
      else if (index(sl, "use ") == 1 .or. index(sl, "use,") == 1 .or. index(sl, "use::") == 1) then
        call use_module_name(s, nm)
        if (len(nm) > 0) then
          call ft_kg_add_triple(kg, cur_mod, "module", "uses", nm, "module", prov)
        end if
      else if (index(sl, "type ") == 1 .or. index(sl, "type,") == 1 .or. index(sl, "type::") == 1) then
        p_col = index(s, "::")
        if (p_col > 0) then
          call next_ident(s, p_col + 2, nm)
          if (len(nm) > 0) then
            call ft_kg_add_triple(kg, cur_mod, "module", "defines_type", nm, "type", prov)
          end if
        end if
      else if (index(sl, "end subroutine") == 0 .and. index(sl, "subroutine ") > 0) then
        p = index(sl, "subroutine ")
        call next_ident(s, p + 11, nm)
        if (len(nm) > 0) then
          call ft_kg_add_triple(kg, cur_mod, "module", "defines_subroutine", nm, "subroutine", prov)
        end if
      else if (index(sl, "end function") == 0 .and. index(sl, "function ") > 0) then
        p = index(sl, "function ")
        call next_ident(s, p + 9, nm)
        if (len(nm) > 0) then
          call ft_kg_add_triple(kg, cur_mod, "module", "defines_function", nm, "function", prov)
        end if
      end if
    end do
    close (u)
    status = ft_status_ok()
  end subroutine ft_kg_index_fortran_file

  !> Load arbitrary TSV ontology triples (subject<TAB>predicate<TAB>object[<TAB>source]).
  subroutine ft_kg_load_tsv(kg, path, status)
    type(ft_kg_t), intent(inout) :: kg
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, p1, p2, p3
    character(len=512) :: raw
    character(len=:), allocatable :: s, s1, s2, s3, s4

    open (newunit=u, file=path, status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open TSV ontology file: " // trim(path))
      return
    end if
    do
      read (u, '(a)', iostat=ios) raw
      if (ios == iostat_end) exit
      if (ios /= 0) exit
      s = trim(raw)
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
      call ft_kg_add_triple(kg, s1, "entity", s2, s3, "entity", s4)
    end do
    close (u)
    status = ft_status_ok()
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
    integer :: depth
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
    if (exact) then
      do i = 1, len(ql)
        if (.not. is_ident_char(ql(i:i))) ql(i:i) = " "
      end do
      ql = " "//ql//" "
    end if
    do i = 1, kg%n_nodes
      if (exact) then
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
