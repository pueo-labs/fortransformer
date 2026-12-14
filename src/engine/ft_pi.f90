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
  use ft_team, only: ft_team_run, ft_team_result_t, ft_bb_snapshot, ft_team_save_trace_md
  use ft_retrieval, only: ft_citations_valid, ft_evidence_instruction
  use ft_retrieval, only: ft_documents_t, ft_documents_add, ft_documents_search, ft_documents_clear, ft_display_text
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
        tree%nodes(i)%role, ": ", ft_display_text(preview)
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
    type(ft_team_result_t) :: team
    type(ft_documents_t) :: docs
    logical :: run_team, have_board, files_enabled, require_sources
    integer :: passages, budget, last_tokens
    character(:), allocatable :: evidence, previous, question, cited, answer, last_evidence
    type(ft_status_t) :: st
    integer, allocatable :: chain(:)
    integer :: n_chain, ios, nid, fid, sp_pos, n_m, i
    logical :: ok
    character(len=2049) :: raw_in
    character(len=:), allocatable :: line, arg1, arg2, kg_ctx, goal_aug

    call ft_tree_init(tree)
    call ft_kg_init(kg)
    kg_ctx = ""
    have_board = .false.
    files_enabled = .true.
    require_sources = .false.
    last_tokens = 0
    last_evidence = ""
    ! Cap evidence bytes separately from history and the requested generation.
    budget = max(0,min(1536,(kv%n_ctx-max_tokens)/2))

    write (output_unit, '(a)') repeat("=", 78)
    write (output_unit, '(a)') "FORTRANSFORMER PI-FORTRAN SESSION-TREE HARNESS (100% STANDARD FORTRAN 2018)"
    write (output_unit, '(a,a,a)') "  model: ", ft_display_text(trim(model%hp%name)), &
      "   /help  /add  /find  /team  /board  /context  /tree  /quit"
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
      line = trim(adjustl(ft_display_text(raw_in)))
      if (len(line) == 0) cycle

      if (line == "/quit" .or. line == "/exit") then
        exit
      else if (line == "/help") then
        write (output_unit, '(a)') "  /add <path>          add local UTF-8 text for all branches"
        write (output_unit, '(a)') "  /grounded on|off     require a distinctive word or whole graph ID (default off)"
        write (output_unit, '(a)') "  /sources             show session document IDs"
        write (output_unit, '(a)') "  /find <query>        preview text and graph matches without a model call"
        write (output_unit, '(a)') "  /evidence            show sources sent on the last successful turn"
        write (output_unit, '(a)') "  /clear-sources       forget searchable text and graph, keep history"
        write (output_unit, '(a)') "  /team <question>     ask planner, executor and reviewer on this branch"
        write (output_unit, '(a)') "  /board               inspect the last team round history"
        write (output_unit, '(a)') "  /trace <file.md>     export the team board to a new Markdown file"
        write (output_unit, '(a)') "  /context             show session limits and retrieval state"
        write (output_unit, '(a)') "  /tree                show session DAG tree"
        write (output_unit, '(a)') "  /fork <id> [name]    fork new branch from node <id>"
        write (output_unit, '(a)') "  /checkout <id>       switch active head to node <id>"
        write (output_unit, '(a)') "  /index <file.f90>    index Fortran file into knowledge graph"
        write (output_unit, '(a)') "  /kg <query>          query 2-hop knowledge graph context"
        write (output_unit, '(a)') "  /save <file.jsonl>   save session DAG to a new JSONL file"
        write (output_unit, '(a)') "  /quit or /exit       leave pi-fortran REPL"
      else if (line == "/grounded on" .or. line == "/grounded off") then
        require_sources = line == "/grounded on"
        write (output_unit, '(a,l1)') "  Require evidence before generation: ", require_sources
        if (require_sources) write (output_unit, '(a)') "  Ask self-contained questions. History stays out of the prompt."
      else if (line == "/context") then
        write (output_unit, '(a,l1,a,i0)') "  grounded=", require_sources, "  evidence_budget_bytes=", budget
        write (output_unit, '(a,i0,a,i0,a,i0,a,i0)') "  nodes=", tree%n_nodes, "/", FT_PI_MAX_NODES, &
          "  context_limit=", kv%n_ctx, "  last_agent_prompt_tokens=", last_tokens
        write (output_unit, '(a,i0,a,i0,a,i0,a,l1)') "  files=", docs%files, "  passages=", docs%count, &
          "  triples=", kg%n_edges, "  model_file_tools=", files_enabled
      else if (line == "/sources") then
        write (output_unit, '(a,i0,a,i0)') "  Session documents=", docs%files, "  graph triples=", kg%n_edges
        do i = 1, docs%files
          write (output_unit, '(a,i0,a,a)') "  [D", i, "] ", trim(docs%paths(i))
        end do
      else if (line == "/clear-sources") then
        call ft_documents_clear(docs)
        call ft_kg_free(kg)
        call ft_kg_init(kg)
        call forget_view()
        write (output_unit, '(a)') "  Sources cleared. History retained. File permissions unchanged."
      else if (index(line,"/add ") == 1) then
        call ft_documents_add(docs,trim(adjustl(line(6:))),st)
        if (ft_is_ok(st)) then
          files_enabled = .false.
          write (output_unit, '(a,i0,a,a)') "  Added [D", docs%files, "] ", trim(docs%paths(docs%files))
          write (output_unit, '(a)') "  Shared across branches. Model file tools disabled until exit."
        else
          write (output_unit, '(a)') "  import error: "//st%message
        end if
      else if (index(line, "/find ") == 1) then
        call retrieve(trim(adjustl(line(7:))),evidence)
        if (len(evidence) == 0) write (output_unit, '(a)') "  No matching passages or graph edges."
        if (len(evidence) > 0) write (output_unit, '(a)') evidence
      else if (line == "/evidence") then
        if (len(last_evidence) == 0) write (output_unit, '(a)') "  No retrieved evidence."
        if (len(last_evidence) > 0) write (output_unit, '(a)') last_evidence
      else if (line == "/board" .or. index(line, "/trace ") == 1) then
        if (.not. have_board) then
          write (output_unit, '(a)') "  No team board. Use /team <question>."
        else if (line == "/board") then
          write (output_unit, '(a)') ft_display_text(ft_bb_snapshot(team%board))
        else
          call ft_team_save_trace_md(trim(adjustl(line(8:))),model%hp%name,team,st)
          if (ft_is_ok(st)) then
            write (output_unit, '(a)') "  Team trace saved."
          else
            write (output_unit, '(a)') "  trace error: "//st%message
          end if
        end if
      else if (line == "/tree") then
        call ft_tree_print(tree, output_unit)
      else if (index(line, "/fork ") == 1) then
        arg1 = trim(adjustl(line(7:)))
        sp_pos = index(arg1, ' ')
        if (sp_pos > 1) then
          call parse_id(arg1(:sp_pos-1))
          arg2 = trim(adjustl(arg1(sp_pos + 1:)))
        else
          call parse_id(arg1)
          arg2 = "exp"
        end if
        if (ios == 0) then
          call ft_tree_fork(tree, fid, arg2, ok)
          if (ok) call forget_view()
          if (ok) then
            write (output_unit, '(a,a,a,i0)') "  forked branch '", arg2, "' at node #", fid
          else
            write (output_unit, '(a)') "  error: invalid fork node or branch name"
          end if
        else
          write (output_unit, '(a)') "  usage: /fork <node_id> [branch_name]"
        end if
      else if (index(line, "/checkout ") == 1) then
        call parse_id(trim(adjustl(line(11:))))
        if (ios == 0) then
          call ft_tree_checkout(tree, fid, ok)
          if (ok) call forget_view()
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
        files_enabled = .false.
        write (output_unit, '(a)') "  Graph shared across branches. Model file tools disabled until exit."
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
        write (output_unit, '(a)') ft_display_text(kg_ctx)
      else if (index(line, "/save ") == 1) then
        arg1 = trim(adjustl(line(7:)))
        call ft_tree_save_jsonl(tree, arg1, st)
        if (ft_is_ok(st)) then
          write (output_unit, '(a,a)') "  saved session DAG to ", arg1
        else
          write (output_unit, '(a,a)') "  save error: ", st%message
        end if
      else if (line(1:1) == "/" .and. index(line,"/team ") /= 1) then
        write (output_unit, '(a,a)') "  unknown or incomplete command: ", line
        write (output_unit, '(a)') "  type /help for available commands."
      else
        if (tree%n_nodes > FT_PI_MAX_NODES-2) then
          write (output_unit, '(a)') "  Session full. Save and start a new session."
          cycle
        end if
        run_team = index(line,"/team ") == 1
        question = line
        if (run_team) question = trim(adjustl(line(7:)))
        call retrieve(question,evidence)
        if (len(evidence) == 0) then
          if (require_sources) then
            write (output_unit,'(a)') "  No matching evidence in budget. Skipped generation. Try /find or /sources."
            cycle
          end if
          if (docs%files > 0 .or. kg%n_edges > 0) then
            write (output_unit,'(a)') "  No matching evidence in budget. Answering without sources."
          end if
        end if
        ! Previous answers can carry labels for different facts. Grounded
        ! prompts use only the current question and the current source set.
        if (require_sources) then
          n_chain = 0
          allocate(chain(0))
        else
          call ft_tree_lineage(tree,chain,n_chain)
        end if
        previous = ""
        if (run_team) then
          ! Give the team a bounded handoff from this lineage only.
          do i = max(1,n_chain-1), n_chain
            nid = chain(i)
            previous = previous//tree%nodes(nid)%role//": "// &
              ft_display_text(tree%nodes(nid)%content(:min(192,len(tree%nodes(nid)%content))))//new_line("a")
          end do
        else
          if (len(evidence) > 0) then
            call ft_context_init(ctx,ft_evidence_instruction())
          else
            call ft_context_init(ctx,pi_minimal_system_prompt())
          end if
          do i = 1, n_chain
            call ft_context_add_msg(ctx, tree%nodes(chain(i))%role, tree%nodes(chain(i))%content)
          end do
        end if
        deallocate(chain)
        goal_aug = previous
        if (.not. files_enabled .and. len(evidence) == 0) goal_aug = goal_aug//"File tools are disabled."//new_line("a")
        if (len(evidence) > 0) then
          if (.not. run_team) goal_aug = "Source excerpts:"//new_line("a")//evidence//new_line("a")//"Question: "
          write (output_unit,'(a,i0,a,i0,a)') "  Retrieved ", passages, " passages and ", n_m, " edges. See /evidence."
        end if
        goal_aug = goal_aug//question
        if (run_team) then
          have_board = .false.
          write (output_unit,'(a)') "  Team running. Planner, executor and reviewer share one local model."
          flush(output_unit)
          call ft_team_run(model, kv, ws, goal_aug, 2, 3, max_tokens, sp, rng, team, st, &
            chat_fmt=chat_fmt, no_think=no_think, use_opt=use_opt, use_par=use_par, allow_files=files_enabled, &
            evidence=evidence)
          if (ft_is_ok(st)) then
            have_board = .true.
            last_tokens = 0
            write (output_unit,'(a,a,a,i0,a,i0,a,i0)') "  Review=", team%verdict, "  rounds=", team%n_rounds, &
              "  tools=", team%total_tool_calls, "  generated=", team%total_generated
            answer = team%final_answer
            if (.not. team%verified) answer = "[Unverified draft] "//answer
          end if
        else
          call ft_agent_run(model, kv, ws, ctx, goal_aug, 3, max_tokens, sp, rng, ares, st, &
            chat_fmt=chat_fmt, no_think=no_think, use_opt=use_opt, use_par=use_par, allow_files=files_enabled)
          if (ft_is_ok(st)) then
            answer = ares%final_answer
            if (len(evidence) > 0) then
              if (.not. ft_citations_valid(answer,evidence)) answer = "[Source check failed] "//answer
            end if
            last_tokens = ares%final_ctx_tokens
          end if
        end if
        if (.not. ft_is_ok(st)) then
          write (output_unit, '(a,a)') "  error: ", ft_display_text(st%message)
        else
          last_evidence = evidence
          call ft_tree_append(tree, "user", question, nid)
          call ft_tree_append(tree, "assistant", answer, nid)
          write (output_unit, '(a,i0,a,a)') "  [#", nid, "] ", ft_display_text(trim(answer))
        end if
      end if
    end do
    call ft_kg_free(kg)
  contains
    subroutine parse_id(value)
      character(*), intent(in) :: value
      ios = 1
      if (len(value) == 0 .or. verify(value,"0123456789") /= 0) return
      read (value, *, iostat=ios) fid
    end subroutine

    subroutine forget_view()
      last_evidence = ""
      last_tokens = 0
      have_board = .false.
    end subroutine

    subroutine retrieve(query, text)
      character(*), intent(in) :: query
      character(:), allocatable, intent(out) :: text
      character(16) :: label
      character(:), allocatable :: rows, record, seeds, search_query
      integer :: pos, last, limit
      n_m = 0
      kg_ctx = ""
      search_query = query
      if (kg%n_edges > 0 .and. budget >= 256) then
        limit = min(640,budget/2)
        call ft_kg_query_context(kg,query,2,limit,rows,n_m,whole_ids=require_sources,seed_terms=seeds)
        ! In strict code questions, generic words such as "defined" can
        ! otherwise bring unrelated prose into a precise identifier lookup.
        if (require_sources .and. len(seeds) > 0) search_query = seeds
        ! Drop the echoed query. Number whole graph edges for this turn.
        n_m = 0
        pos = index(rows,new_line("a"))
        do while (pos > 0)
          last = index(rows(pos+1:),new_line("a"))
          if (last == 0) last = len(rows)-pos+1
          write(label,'("[G",i0,"]")') n_m+1
          record = trim(label)//" "//rows(pos+1:pos+last-1)
          if (len(kg_ctx) > 0) record = new_line("a")//record
          if (len(kg_ctx)+len(record) > limit) exit
          kg_ctx = kg_ctx//record
          n_m = n_m+1
          pos = pos+last
          if (pos > len(rows)) exit
        end do
      end if
      call ft_documents_search(docs,search_query,budget-len(kg_ctx)-min(1,n_m),cited,passages,selective=require_sources)
      text = cited
      if (n_m > 0) then
        if (len(text) > 0) text = text//new_line("a")
        text = text//ft_display_text(kg_ctx)
      end if
    end subroutine
  end subroutine ft_pi_repl

end module ft_pi
