!> Pure standard Fortran 2018 pi-style Minimal Composable Session-Tree Harness:
!>   - Git-style DAG Session Tree (ft_session_tree_t): immutable append-only nodes
!>     supporting /tree, /fork <id> [branch], and /checkout <id> to rewind past
!>     hallucinations or branch hypotheses without polluting the trunk context
!>   - JSONL export to a new file (/save <file.jsonl>)
!>   - Integrated CSR Ontology Knowledge Graph injection (/index <file.f90>, /kg <query>)
!>   - Sub-300-token minimal system prompt + exact local tools + KV prefix reuse
module ft_pi
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_eor
  use ft_kinds, only: int32, int64, real32
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, FT_ERR_IO
  use ft_kv_cache, only: ft_kv_cache_t
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_rng, only: ft_rng_t
  use ft_sampler, only: ft_sampler_params_t
  use ft_chat, only: FT_CHAT_AUTO
  use ft_eval, only: ft_json_escape
  use ft_agent, only: ft_context_t, ft_agent_result_t, ft_context_init, &
                      ft_context_add_msg, ft_agent_run
  use ft_graph, only: ft_kg_t, ft_kg_init, ft_kg_free, ft_kg_index_fortran_file, &
                      ft_kg_build_csr, ft_kg_query_context
  implicit none
  private

  public :: FT_PI_MAX_NODES, ft_session_node_t, ft_session_tree_t
  public :: ft_tree_init, ft_tree_append, ft_tree_fork, ft_tree_checkout, &
            ft_tree_lineage, ft_tree_print, ft_tree_save_jsonl, ft_pi_repl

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

contains

  pure function pi_minimal_system_prompt() result(s)
    character(len=:), allocatable :: s
    s = "You are pi-fortran, a minimal scientific & Fortran coding harness. " // &
        "Be concise, exact, and grounded in tool and knowledge-graph evidence. " // &
        "To call a tool output ONLY: <tool_call>{""name"":""TOOL"",""arguments"":{...}}</tool_call> " // &
        "Tools: calculator({expr}), integrate({expr}), solve({expr}), fft({expr}), units({expr}), " // &
        "read_file({path}), token_count({text}), memory_store({key,value}), memory_recall({key}), model_info({path})."
  end function pi_minimal_system_prompt

  subroutine ft_tree_init(tree)
    type(ft_session_tree_t), intent(out) :: tree
    tree%n_nodes = 0
    tree%head_id = 0
    tree%active_branch = "main"
  end subroutine ft_tree_init

  subroutine ft_tree_append(tree, role, content, new_id)
    type(ft_session_tree_t), intent(inout) :: tree
    character(len=*), intent(in) :: role, content
    integer, intent(out) :: new_id

    if (tree%n_nodes >= FT_PI_MAX_NODES) then
      new_id = 0
      return
    end if
    tree%n_nodes = tree%n_nodes + 1
    new_id = tree%n_nodes
    tree%nodes(new_id)%id = new_id
    tree%nodes(new_id)%parent_id = tree%head_id
    tree%nodes(new_id)%branch = tree%active_branch
    tree%nodes(new_id)%role = trim(role)
    tree%nodes(new_id)%content = content
    tree%head_id = new_id
  end subroutine ft_tree_append

  !> Fork a new branch starting from any existing node_id (0 = fresh root).
  subroutine ft_tree_fork(tree, from_id, branch_name, ok)
    type(ft_session_tree_t), intent(inout) :: tree
    integer, intent(in) :: from_id
    character(len=*), intent(in) :: branch_name
    logical, intent(out) :: ok

    ok = .false.
    if (from_id < 0 .or. from_id > tree%n_nodes) return
    if (len_trim(branch_name) == 0) return
    tree%head_id = from_id
    tree%active_branch = trim(branch_name)
    ok = .true.
  end subroutine ft_tree_fork

  subroutine ft_tree_checkout(tree, target_id, ok)
    type(ft_session_tree_t), intent(inout) :: tree
    integer, intent(in) :: target_id
    logical, intent(out) :: ok

    ok = .false.
    if (target_id < 0 .or. target_id > tree%n_nodes) return
    tree%head_id = target_id
    if (target_id > 0) tree%active_branch = tree%nodes(target_id)%branch
    ok = .true.
  end subroutine ft_tree_checkout

  !> Return ordered root->head node IDs along the active branch lineage.
  subroutine ft_tree_lineage(tree, chain, n_chain)
    type(ft_session_tree_t), intent(in) :: tree
    integer, allocatable, intent(out) :: chain(:)
    integer, intent(out) :: n_chain
    integer :: rev(FT_PI_MAX_NODES), cur, i

    n_chain = 0
    cur = tree%head_id
    do while (cur > 0 .and. n_chain < FT_PI_MAX_NODES)
      n_chain = n_chain + 1
      rev(n_chain) = cur
      cur = tree%nodes(cur)%parent_id
    end do
    allocate (chain(n_chain))
    do i = 1, n_chain
      chain(i) = rev(n_chain - i + 1)
    end do
  end subroutine ft_tree_lineage

  subroutine ft_tree_print(tree, unit)
    type(ft_session_tree_t), intent(in) :: tree
    integer, intent(in), optional :: unit
    integer :: u, i
    character(len=2) :: mark
    character(len=:), allocatable :: preview

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a,a,a,i0,a,i0)') "  [Session Tree] branch=", tree%active_branch, &
      "  head=#", tree%head_id, "  nodes=", tree%n_nodes
    do i = 1, tree%n_nodes
      if (i == tree%head_id) then
        mark = "* "
      else
        mark = "  "
      end if
      preview = tree%nodes(i)%content(1:min(52, len(tree%nodes(i)%content)))
      write (u, '(2x,a,a,i0,a,i0,1x,a,1x,a,a,a)') mark, "#", tree%nodes(i)%id, &
        "<-#", tree%nodes(i)%parent_id, "[" // tree%nodes(i)%branch // "]", &
        tree%nodes(i)%role, ": ", preview
    end do
  end subroutine ft_tree_print

  subroutine ft_tree_save_jsonl(tree, path, status)
    type(ft_session_tree_t), intent(in) :: tree
    character(len=*), intent(in) :: path
    type(ft_status_t), intent(out) :: status
    integer :: u, ios, i, close_ios

    open (newunit=u, file=path, status="new", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "choose a new writable path: " // trim(path))
      return
    end if
    do i = 1, tree%n_nodes
      if (ios == 0) write (u, '(a,i0,a,i0,a,a,a,a,a,a,a)', iostat=ios) &
        '{"id":', tree%nodes(i)%id, ',"parent":', tree%nodes(i)%parent_id, &
        ',"branch":"', ft_json_escape(tree%nodes(i)%branch), &
        '","role":"', ft_json_escape(tree%nodes(i)%role), &
        '","content":"', ft_json_escape(tree%nodes(i)%content), '"}'
    end do
    close (u, iostat=close_ios)
    if (ios /= 0 .or. close_ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "write error saving JSONL session: " // trim(path))
      return
    end if
    status = ft_status_ok()
  end subroutine ft_tree_save_jsonl

  !> Interactive pi-style DAG session-tree REPL with /tree, /fork, /checkout,
  !> /index <file.f90>, /kg <query>, /save <file.jsonl>, and /quit.
  subroutine ft_pi_repl(model, kv, ws, sp, rng, chat_fmt, no_think, use_opt, use_par, max_tokens)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_sampler_params_t), intent(in) :: sp
    type(ft_rng_t), intent(inout) :: rng
    integer, intent(in) :: chat_fmt, max_tokens
    logical, intent(in) :: no_think, use_opt, use_par

    type(ft_session_tree_t) :: tree
    type(ft_kg_t) :: kg
    type(ft_context_t) :: ctx
    type(ft_agent_result_t) :: ares
    type(ft_status_t) :: st
    integer, allocatable :: chain(:)
    integer :: n_chain, ios, nid, fid, sp_pos, n_m, i
    logical :: ok
    character(len=2049) :: raw_in
    character(len=:), allocatable :: line, arg1, arg2, kg_ctx, goal_aug

    call ft_tree_init(tree)
    call ft_kg_init(kg)
    kg_ctx = ""

    write (output_unit, '(a)') repeat("=", 78)
    write (output_unit, '(a)') "FORTRANSFORMER PI-FORTRAN SESSION-TREE HARNESS (100% STANDARD FORTRAN 2018)"
    write (output_unit, '(a,a,a)') "  model: ", trim(model%hp%name), &
      "   commands: /help /tree /fork <id> [name] /checkout <id> /index <f90> /kg <q> /save <jsonl> /quit"
    write (output_unit, '(a)') repeat("=", 78)

    do
      write (output_unit, '(a,a,a,i0,a)', advance='no') "pi[", tree%active_branch, "@#", tree%head_id, "]> "
      flush (output_unit)
      read (input_unit, '(a)', advance="no", iostat=ios) raw_in
      if (ios == 0) then
        ! Discard the rest of this record. Never execute a truncated command.
        read (input_unit, '(a)', iostat=ios) raw_in
        write (output_unit, '(a)') "Line too long. Limit 2048 bytes."
        cycle
      end if
      if (ios /= iostat_eor) exit
      line = trim(adjustl(raw_in))
      if (len(line) == 0) cycle

      if (line == "/quit" .or. line == "/exit") then
        exit
      else if (line == "/help") then
        write (output_unit, '(a)') "  /tree                show session DAG tree"
        write (output_unit, '(a)') "  /fork <id> [name]    fork new branch from node <id>"
        write (output_unit, '(a)') "  /checkout <id>       switch active head to node <id>"
        write (output_unit, '(a)') "  /index <file.f90>    index Fortran file into knowledge graph"
        write (output_unit, '(a)') "  /kg <query>          query 2-hop knowledge graph context"
        write (output_unit, '(a)') "  /save <file.jsonl>   save session DAG to a new JSONL file"
        write (output_unit, '(a)') "  /quit or /exit       leave pi-fortran REPL"
      else if (line == "/tree") then
        call ft_tree_print(tree, output_unit)
      else if (index(line, "/fork ") == 1) then
        arg1 = trim(adjustl(line(7:)))
        sp_pos = index(arg1, ' ')
        if (sp_pos > 1) then
          read (arg1(1:sp_pos - 1), *, iostat=ios) fid
          arg2 = trim(adjustl(arg1(sp_pos + 1:)))
        else
          read (arg1, *, iostat=ios) fid
          arg2 = "exp"
        end if
        if (ios == 0) then
          call ft_tree_fork(tree, fid, arg2, ok)
          if (ok) then
            write (output_unit, '(a,a,a,i0)') "  forked branch '", arg2, "' at node #", fid
          else
            write (output_unit, '(a)') "  error: invalid fork node or branch name"
          end if
        else
          write (output_unit, '(a)') "  usage: /fork <node_id> [branch_name]"
        end if
      else if (index(line, "/checkout ") == 1) then
        read (line(11:), *, iostat=ios) fid
        if (ios == 0) then
          call ft_tree_checkout(tree, fid, ok)
          if (ok) then
            write (output_unit, '(a,i0,a,a)') "  checked out node #", fid, " on branch ", tree%active_branch
          else
            write (output_unit, '(a)') "  error: invalid node ID"
          end if
        else
          write (output_unit, '(a)') "  usage: /checkout <node_id>"
        end if
      else if (index(line, "/index ") == 1) then
        arg1 = trim(adjustl(line(8:)))
        call ft_kg_index_fortran_file(kg, arg1, st)
        if (ft_is_ok(st)) then
          call ft_kg_build_csr(kg)
          write (output_unit, '(a,a,a,i0,a,i0)') "  indexed ", arg1, " -> nodes=", kg%n_nodes, " triples=", kg%n_edges
        else
          write (output_unit, '(a,a)') "  index error: ", st%message
        end if
      else if (index(line, "/kg ") == 1) then
        arg1 = trim(adjustl(line(5:)))
        call ft_kg_query_context(kg, arg1, 2, 1024, kg_ctx, n_m)
        write (output_unit, '(a)') kg_ctx
      else if (index(line, "/save ") == 1) then
        arg1 = trim(adjustl(line(7:)))
        call ft_tree_save_jsonl(tree, arg1, st)
        if (ft_is_ok(st)) then
          write (output_unit, '(a,a)') "  saved session DAG to ", arg1
        else
          write (output_unit, '(a,a)') "  save error: ", st%message
        end if
      else if (line(1:1) == "/") then
        write (output_unit, '(a,a)') "  unknown or incomplete command: ", line
        write (output_unit, '(a)') "  type /help for available commands."
      else
        ! Build isolated context from current DAG lineage + optional KG neighborhood
        call ft_context_init(ctx, pi_minimal_system_prompt())
        call ft_tree_lineage(tree, chain, n_chain)
        do i = 1, n_chain
          call ft_context_add_msg(ctx, tree%nodes(chain(i))%role, tree%nodes(chain(i))%content)
        end do
        deallocate (chain)

        if (kg%n_edges > 0) then
          call ft_kg_query_context(kg, line, 2, 640, kg_ctx, n_m)
          if (n_m > 0) then
            goal_aug = kg_ctx // new_line('a') // new_line('a') // line
          else
            goal_aug = line
          end if
        else
          goal_aug = line
        end if

        call ft_agent_run(model, kv, ws, ctx, goal_aug, 3, max_tokens, sp, rng, ares, st, &
                          chat_fmt=chat_fmt, no_think=no_think, use_opt=use_opt, use_par=use_par)
        if (.not. ft_is_ok(st)) then
          write (output_unit, '(a,a)') "  error: ", st%message
        else
          call ft_tree_append(tree, "user", line, nid)
          call ft_tree_append(tree, "assistant", ares%final_answer, nid)
          write (output_unit, '(a,i0,a,a)') "  [#", nid, "] ", trim(ares%final_answer)
        end if
      end if
    end do
    call ft_kg_free(kg)
  end subroutine ft_pi_repl

end module ft_pi
