!> Pure standard Fortran 2018 Agent2Agent (A2A) Protocol support:
!>   - Linux Foundation A2A Agent Card manifest generator (agent-card.json)
!>   - Stateful A2A Task lifecycle (submitted -> working -> completed | failed)
!>   - Decoupled Message Parts vs structured Deliverable Artifacts
!>   - Pure-Fortran stdio JSON-RPC 2.0 A2A task dispatcher (tasks/send, message/send)
!>   - Zero sockets, zero C, zero network calls, zero external dependencies
module ft_a2a
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  use ft_kinds, only: int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_kv_cache, only: ft_kv_cache_t
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_rng, only: ft_rng_t, ft_rng_seed
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default
  use ft_eval, only: ft_json_escape, ft_json_real64
  use ft_agent, only: ft_context_t, ft_agent_result_t, ft_calc_eval, &
                      ft_context_init, ft_agent_run
  use ft_team, only: ft_team_result_t, ft_team_run
  implicit none
  private

  public :: ft_a2a_task_t, ft_a2a_agent_card_json, ft_a2a_task_json
  public :: ft_a2a_handle_line, ft_a2a_serve_stdio

  type :: ft_a2a_task_t
    character(len=:), allocatable :: task_id
    character(len=:), allocatable :: state        ! submitted, working, completed, failed
    character(len=:), allocatable :: skill_id
    character(len=:), allocatable :: input_text
    character(len=:), allocatable :: message_text
    character(len=:), allocatable :: artifact_name
    character(len=:), allocatable :: artifact_text
  end type ft_a2a_task_t

contains

  !> Generate a standards-compliant A2A Agent Card JSON manifest (/.well-known/agent-card.json).
  pure function ft_a2a_agent_card_json(model_name, arch_name) result(out)
    character(len=*), intent(in), optional :: model_name, arch_name
    character(len=:), allocatable :: out, m_desc

    if (present(model_name) .and. present(arch_name)) then
      m_desc = "100% standard Fortran 2018 local transformer, agent, and ontology engine (" // &
               trim(model_name) // ", arch=" // trim(arch_name) // ")"
    else
      m_desc = "100% standard Fortran 2018 local transformer, agent, and ontology engine"
    end if

    out = '{"protocolVersion":"0.3.0","name":"fortransformer",' // &
          '"description":"' // ft_json_escape(m_desc) // '",' // &
          '"version":"1.0.0-rc1","transport":"stdio-jsonrpc-2.0",' // &
          '"capabilities":{"streaming":false,"pushNotifications":false,"stateTransitionHistory":true},' // &
          '"defaultInputModes":["text/plain","application/json"],' // &
          '"defaultOutputModes":["text/plain","application/json"],' // &
          '"skills":[' // &
          '{"id":"scientific_agent","name":"Scientific ReAct Agent",' // &
          '"description":"Multi-step ReAct loop with exact IEEE 754 real64 Fortran calculator and sandboxed tools"},' // &
          '{"id":"blackboard_team","name":"Blackboard Verifier Bot Team",' // &
          '"description":"Isolated-context Planner, Executor, and Verifier multi-agent orchestration"},' // &
          '{"id":"ontology_graph","name":"CSR Knowledge Graph Engine",' // &
          '"description":"Compressed Sparse Row Fortran codebase ontology indexing and k-hop BFS retrieval"},' // &
          '{"id":"gguf_audit","name":"Offline GGUF & Numerical Audit",' // &
          '"description":"Zero-network GGUF v3 validation, FIPS 180-4 SHA-256, perplexity, logit lens, and KL drift"}' // &
          ']}'
  end function ft_a2a_agent_card_json

  !> Serialize an A2A Task with decoupled status message and structured Artifact.
  pure function ft_a2a_task_json(t) result(out)
    type(ft_a2a_task_t), intent(in) :: t
    character(len=:), allocatable :: out

    out = '{"id":"' // ft_json_escape(t%task_id) // '","status":{"state":"' // &
          ft_json_escape(t%state) // '","message":{"role":"agent","parts":[{"kind":"text","text":"' // &
          ft_json_escape(t%message_text) // '"}]}},"artifacts":[{"name":"' // &
          ft_json_escape(t%artifact_name) // '","parts":[{"kind":"text","text":"' // &
          ft_json_escape(t%artifact_text) // '"}]}]}'
  end function ft_a2a_task_json

  pure subroutine extract_str(js, key, val, found)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    character(len=:), allocatable :: needle
    integer :: p, c, i, n

    found = .false.; val = ""
    needle = '"' // trim(key) // '"'
    p = index(js, needle); if (p <= 0) return
    n = len(js)
    c = index(js(p + len(needle):n), ':'); if (c <= 0) return
    i = p + len(needle) + c
    do while (i <= n)
      if (js(i:i) /= ' ' .and. js(i:i) /= char(9)) exit
      i = i + 1
    end do
    if (i > n) return
    if (js(i:i) /= '"') return
    i = i + 1
    do while (i <= n)
      if (js(i:i) == '"') then
        found = .true.; return
      end if
      if (js(i:i) == '\' .and. i + 1 <= n) i = i + 1
      val = val // js(i:i)
      i = i + 1
    end do
  end subroutine extract_str

  !> Handle one JSON-RPC 2.0 A2A request (agent/card, tasks/send, message/send).
  subroutine ft_a2a_handle_line(line, reply, has_model, use_par, model, kv, ws)
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: reply
    logical, intent(in) :: has_model, use_par
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws

    character(len=:), allocatable :: s, method, tid, txt, skill
    logical :: fm, ft, fx, fs, m_ok
    type(ft_a2a_task_t) :: task
    type(ft_context_t) :: ctx
    type(ft_agent_result_t) :: ares
    type(ft_team_result_t) :: tres
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_status_t) :: st
    real(real64) :: cval

    s = trim(adjustl(line))
    if (len(s) == 0) then
      reply = '{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}'
      return
    end if
    if (s(1:1) /= '{') then
      reply = '{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}'
      return
    end if

    call extract_str(s, "method", method, fm)
    if (.not. fm) then
      reply = '{"jsonrpc":"2.0","id":null,"error":{"code":-32600,"message":"Missing method"}}'
      return
    end if

    m_ok = (has_model .and. present(model) .and. present(kv) .and. present(ws))

    select case (method)
    case ("agent/card")
      if (m_ok) then
        reply = '{"jsonrpc":"2.0","id":"card","result":' // &
                ft_a2a_agent_card_json(model%hp%name, model%hp%arch) // '}'
      else
        reply = '{"jsonrpc":"2.0","id":"card","result":' // ft_a2a_agent_card_json() // '}'
      end if

    case ("tasks/send", "message/send")
      call extract_str(s, "taskId", tid, ft)
      if (.not. ft) tid = "ft-task-1"
      call extract_str(s, "text", txt, fx)
      if (.not. fx) then
        reply = '{"jsonrpc":"2.0","id":"' // ft_json_escape(tid) // &
                '","error":{"code":-32602,"message":"Missing message text part"}}'
        return
      end if
      call extract_str(s, "skill", skill, fs)
      if (.not. fs) skill = "scientific_agent"

      task%task_id = tid
      task%skill_id = skill
      task%input_text = txt
      task%state = "working"

      if (skill == "calculator") then
        call ft_calc_eval(txt, cval, st)
        if (ft_is_ok(st)) then
          task%state = "completed"
          task%message_text = "Computed in IEEE 754 real64 Fortran."
          task%artifact_name = "calculation_result"
          task%artifact_text = ft_json_real64(cval)
        else
          task%state = "failed"
          task%message_text = st%message
          task%artifact_name = "error"
          task%artifact_text = st%message
        end if
      else if (m_ok) then
        sp = ft_sampler_default(); sp%temperature = 0.0_real32
        call ft_rng_seed(rng, 42_int64)
        if (skill == "blackboard_team") then
          call ft_team_run(model, kv, ws, txt, 2, 3, 128, sp, rng, tres, st, &
                           no_think=.true., use_par=use_par)
          if (ft_is_ok(st)) then
            task%state = "completed"
            task%message_text = "Team verdict: " // tres%verdict
            task%artifact_name = "team_deliverable"
            task%artifact_text = tres%final_answer
          else
            task%state = "failed"
            task%message_text = st%message
            task%artifact_name = "error"; task%artifact_text = st%message
          end if
        else
          call ft_context_init(ctx)
          call ft_agent_run(model, kv, ws, ctx, txt, 4, 128, sp, rng, ares, st, &
                            no_think=.true., use_par=use_par)
          if (ft_is_ok(st)) then
            task%state = "completed"
            task%message_text = "Completed via Fortran ReAct agent."
            task%artifact_name = "agent_deliverable"
            task%artifact_text = ares%final_answer
          else
            task%state = "failed"
            task%message_text = st%message
            task%artifact_name = "error"; task%artifact_text = st%message
          end if
        end if
      else
        task%state = "failed"
        task%message_text = "No GGUF model loaded for skill: " // skill
        task%artifact_name = "error"
        task%artifact_text = task%message_text
      end if

      reply = '{"jsonrpc":"2.0","id":"' // ft_json_escape(tid) // &
              '","result":' // ft_a2a_task_json(task) // '}'

    case default
      reply = '{"jsonrpc":"2.0","id":null,"error":{"code":-32601,"message":"Unknown A2A method"}}'
    end select
  end subroutine ft_a2a_handle_line

  subroutine ft_a2a_serve_stdio(has_model, use_par, model, kv, ws)
    logical, intent(in) :: has_model, use_par
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws
    character(len=8192) :: buf
    character(len=:), allocatable :: reply
    integer :: ios

    do
      read (input_unit, '(a)', iostat=ios) buf
      if (ios == iostat_end .or. ios /= 0) exit
      if (len_trim(buf) == 0) cycle
      if (present(model) .and. present(kv) .and. present(ws)) then
        call ft_a2a_handle_line(trim(buf), reply, has_model, use_par, model, kv, ws)
      else
        call ft_a2a_handle_line(trim(buf), reply, .false., use_par)
      end if
      write (output_unit, '(a)') reply
      flush (output_unit)
    end do
  end subroutine ft_a2a_serve_stdio

end module ft_a2a
