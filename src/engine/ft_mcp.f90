!> Pure standard Fortran 2018 Model Context Protocol (MCP) stdio JSON-RPC 2.0 server.
!>
!> Communicates strictly over standard input_unit / output_unit with newline-delimited
!> RFC 8259 JSON-RPC 2.0 messages (zero sockets, zero C, zero network calls, zero daemon).
!> Compatible with MCP stdio hosts (VS Code/Cline, Goose, OpenHands, desktop clients).
module ft_mcp
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end, iostat_eor
  use ft_kinds, only: FT_VERSION, int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_sha256, only: ft_compiler_version_str
  use ft_f16, only: ft_f16_lut_ready
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset
  use ft_kv_pool, only: ft_kv_pool_t, ft_kv_pool_state_key, ft_kv_pool_restore, ft_kv_pool_store
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_tokenizer, only: ft_tokenizer_encode, ft_tokenizer_detokenize
  use ft_rng, only: ft_rng_t, ft_rng_seed
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default
  use ft_forward, only: ft_gen_stats_t, ft_prefill_ref, ft_generate_sampled_ref
  use ft_eval, only: ft_prob_summary_t, ft_eval_probs, ft_json_escape, ft_json_real64, &
                     ft_json_extract_string, ft_json_extract_id
  use ft_agent, only: FT_STOP_ANSWERED, FT_TOOL_SCOPE_MCP, ft_tool_registry_t, &
                      ft_tool_registry_init, ft_tool_registry_find, ft_tools_mcp_list_json, &
                      ft_json_extract_object, ft_agent_stop_name, &
                      ft_context_t, ft_agent_result_t, ft_context_init, ft_agent_run
  use ft_team, only: ft_team_result_t, ft_team_run, ft_team_format_json
  implicit none
  private

  public :: ft_mcp_server_t, ft_mcp_handle_line, ft_mcp_serve_stdio

  character(len=*), parameter :: MCP_PROTO_VER  = "2025-03-26"

  type :: ft_mcp_server_t
    logical :: has_model = .false.
    logical :: use_opt = .false.
    logical :: use_par = .false.
    logical :: no_think = .true.
    integer :: max_tokens = 128
    logical :: allow_files = .false. !! let the model read files under the working directory
    type(ft_tool_registry_t) :: registry
  end type ft_mcp_server_t

contains

  pure subroutine extract_json_str(js, key, val, found, target_depth)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    integer, intent(in), optional :: target_depth
    if (present(target_depth)) then
      call ft_json_extract_string(js, key, val, found, target_depth=target_depth)
    else
      call ft_json_extract_string(js, key, val, found)
    end if
  end subroutine extract_json_str

  !> Extract raw JSON-RPC "id" token (either integer, quoted string, or null).
  pure subroutine extract_json_id(js, id_raw, found)
    character(len=*), intent(in) :: js
    character(len=:), allocatable, intent(out) :: id_raw
    logical, intent(out) :: found
    call ft_json_extract_id(js, id_raw, found)
  end subroutine extract_json_id

  pure function mcp_ok_envelope(id_raw, result_json) result(out)
    character(len=*), intent(in) :: id_raw, result_json
    character(len=:), allocatable :: out
    out = '{"jsonrpc":"2.0","id":' // id_raw // ',"result":' // result_json // '}'
  end function mcp_ok_envelope

  pure function mcp_err_envelope(id_raw, code, msg) result(out)
    character(len=*), intent(in) :: id_raw, msg
    integer, intent(in) :: code
    character(len=:), allocatable :: out
    character(len=16) :: cb
    write (cb, '(i0)') code
    out = '{"jsonrpc":"2.0","id":' // id_raw // ',"error":{"code":' // trim(cb) // &
          ',"message":"' // ft_json_escape(msg) // '"}}'
  end function mcp_err_envelope

  pure function mcp_tool_result(text, is_err) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: is_err
    character(len=:), allocatable :: out
    if (is_err) then
      out = '{"content":[{"type":"text","text":"' // ft_json_escape(text) // '"}],"isError":true}'
    else
      out = '{"content":[{"type":"text","text":"' // ft_json_escape(text) // '"}],"isError":false}'
    end if
  end function mcp_tool_result

  !> Dispatch tools/call using the unified tool registry (built-in + custom host tools).
  subroutine dispatch_mcp_tool_call(srv, reg, id_raw, req_json, tname, has_m_loaded, reply, &
                                    model, kv, ws, kv_pool, pool_state_id)
    type(ft_mcp_server_t), intent(in) :: srv
    type(ft_tool_registry_t), intent(in) :: reg
    character(len=*), intent(in) :: id_raw, req_json, tname
    logical, intent(in) :: has_m_loaded
    character(len=:), allocatable, intent(out) :: reply
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws
    type(ft_kv_pool_t), intent(inout), optional :: kv_pool
    character(len=64), intent(in), optional :: pool_state_id

    character(len=:), allocatable :: args_json, out_txt, arg_text, arg_prompt, arg_goal, canon
    character(len=64) :: nbuf, sid_eff
    integer :: tidx, start_p0, n_stored, n_kv_gen
    logical :: found, has_args, ok_t, fnd, pool_ok
    type(ft_status_t) :: st, st_pool
    integer(int32), allocatable :: ids(:), gids(:), delta_ids(:), store_ids(:)
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats
    type(ft_prob_summary_t) :: psum
    type(ft_context_t) :: ctx
    type(ft_agent_result_t) :: ares
    type(ft_team_result_t) :: tres

    call ft_tool_registry_find(reg, tname, tidx, found, scope=FT_TOOL_SCOPE_MCP)
    if (.not. found) then
      reply = mcp_err_envelope(id_raw, -32602, "Unknown tool: " // tname)
      return
    end if

    call ft_json_extract_object(req_json, "arguments", args_json, has_args, target_depth=2)
    if (.not. has_args) args_json = "{}"

    ! Unified handler dispatch for shared built-ins, gguf_info, and all custom host tools.
    if (associated(reg%tools(tidx)%handler)) then
      call reg%tools(tidx)%handler(args_json, out_txt, ok_t)
      reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .not. ok_t))
      return
    end if

    ! Model-backed built-in MCP server tools.
    canon = reg%tools(tidx)%name
    if (.not. has_m_loaded) then
      reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
      return
    end if

    select case (canon)
    case ("tokenize")
      call extract_json_str(args_json, "text", arg_text, fnd)
      if (.not. fnd) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing text", .true.))
        return
      end if
      call ft_tokenizer_encode(model%tok, arg_text, model%tok%add_bos_default, .false., ids, st)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
      else
        write (nbuf, '(i0," tokens")') size(ids)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(trim(nbuf), .false.))
        deallocate (ids)
      end if

    case ("generate")
      call extract_json_str(args_json, "prompt", arg_prompt, fnd)
      if (.not. fnd) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing prompt", .true.))
        return
      end if
      call ft_tokenizer_encode(model%tok, arg_prompt, model%tok%add_bos_default, .false., ids, st)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        return
      end if
      pool_ok = .false.
      start_p0 = 0
      sid_eff = ""
      if (present(kv_pool)) then
        pool_ok = kv_pool%initialized
        if (pool_ok) then
          if (present(pool_state_id)) then
            sid_eff = pool_state_id
          else
            call ft_kv_pool_state_key(model%hp%name, "none", 1.0_real32, 0, kv%kv_type, sid_eff)
          end if
          call ft_kv_pool_restore(kv_pool, kv, ids, sid_eff, start_p0, st_pool)
          if (.not. ft_is_ok(st_pool)) start_p0 = 0
        end if
      end if
      if (start_p0 == 0) call ft_kv_cache_reset(kv)
      allocate (delta_ids(size(ids) - start_p0))
      delta_ids = ids(start_p0 + 1:)
      sp = ft_sampler_default()
      call ft_rng_seed(rng, 42_int64)
      call ft_generate_sampled_ref(model, kv, ws, delta_ids, srv%max_tokens, sp, rng, gids, st, &
                                   use_opt=srv%use_opt, use_par=srv%use_par, &
                                   start_pos0=start_p0, cached_ids=ids(:start_p0), gen_stats=gstats)
      deallocate (delta_ids)
      if (.not. ft_is_ok(st)) then
        deallocate (ids)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        return
      end if
      if (pool_ok) then
        n_kv_gen = max(0, min(size(gids), kv%n_used - size(ids)))
        allocate (store_ids(size(ids) + n_kv_gen))
        store_ids(1:size(ids)) = ids
        if (n_kv_gen > 0) store_ids(size(ids) + 1:) = gids(1:n_kv_gen)
        call ft_kv_pool_store(kv_pool, kv, store_ids, sid_eff, n_stored, st_pool)
        deallocate (store_ids)
      end if
      deallocate (ids)
      call ft_tokenizer_detokenize(model%tok, gids, out_txt, st)
      deallocate (gids)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
      else
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))
      end if

    case ("eval_probs")
      call extract_json_str(args_json, "prompt", arg_prompt, fnd)
      if (.not. fnd) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing prompt", .true.))
        return
      end if
      call ft_tokenizer_encode(model%tok, arg_prompt, model%tok%add_bos_default, .false., ids, st)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        return
      end if
      pool_ok = .false.
      start_p0 = 0
      sid_eff = ""
      if (present(kv_pool)) then
        pool_ok = kv_pool%initialized
        if (pool_ok) then
          if (present(pool_state_id)) then
            sid_eff = pool_state_id
          else
            call ft_kv_pool_state_key(model%hp%name, "none", 1.0_real32, 0, kv%kv_type, sid_eff)
          end if
          call ft_kv_pool_restore(kv_pool, kv, ids, sid_eff, start_p0, st_pool)
          if (.not. ft_is_ok(st_pool)) start_p0 = 0
        end if
      end if
      if (start_p0 == 0) call ft_kv_cache_reset(kv)
      allocate (delta_ids(size(ids) - start_p0))
      delta_ids = ids(start_p0 + 1:)
      call ft_prefill_ref(model, kv, ws, delta_ids, st, use_opt=srv%use_opt, use_par=srv%use_par, &
                          start_pos0=start_p0)
      deallocate (delta_ids)
      if (.not. ft_is_ok(st)) then
        deallocate (ids)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        return
      end if
      if (pool_ok) call ft_kv_pool_store(kv_pool, kv, ids, sid_eff, n_stored, st_pool)
      deallocate (ids)
      call ft_eval_probs(ws%logits, model%hp%n_vocab, 5, psum, st)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        return
      end if
      out_txt = "H_bits=" // ft_json_real64(psum%entropy_bits) // &
                ", top1_prob=" // ft_json_real64(psum%top1_prob) // &
                ", top5_mass=" // ft_json_real64(psum%top5_mass)
      reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))

    case ("agent_run")
      call extract_json_str(args_json, "goal", arg_goal, fnd)
      if (.not. fnd) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing goal", .true.))
        return
      end if
      call ft_context_init(ctx, registry=reg)
      sp = ft_sampler_default()
      call ft_rng_seed(rng, 42_int64)
      call ft_agent_run(model, kv, ws, ctx, arg_goal, 4, srv%max_tokens, sp, rng, ares, st, &
                        no_think=srv%no_think, use_opt=srv%use_opt, use_par=srv%use_par, &
                        allow_files=srv%allow_files, registry=reg, kv_pool=kv_pool, &
                        pool_state_id=pool_state_id)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
      else if (ares%stop_reason /= FT_STOP_ANSWERED .and. len_trim(ares%final_answer) == 0) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result( &
          "error: agent stopped (" // ft_agent_stop_name(ares%stop_reason) // ")", .true.))
      else
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(ares%final_answer, .false.))
      end if

    case ("team_run")
      call extract_json_str(args_json, "goal", arg_goal, fnd)
      if (.not. fnd) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing goal", .true.))
        return
      end if
      sp = ft_sampler_default()
      call ft_rng_seed(rng, 42_int64)
      call ft_team_run(model, kv, ws, arg_goal, 2, 3, srv%max_tokens, sp, rng, tres, st, &
                       no_think=srv%no_think, use_opt=srv%use_opt, use_par=srv%use_par, &
                       allow_files=srv%allow_files, registry=reg, kv_pool=kv_pool, &
                       pool_state_id=pool_state_id)
      if (.not. ft_is_ok(st)) then
        reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
      else
        reply = mcp_ok_envelope(id_raw, mcp_tool_result( &
          ft_team_format_json(model%hp%name, arg_goal, tres), .false.))
      end if

    case default
      reply = mcp_err_envelope(id_raw, -32602, "Unknown tool: " // tname)
    end select
  end subroutine dispatch_mcp_tool_call

  !> Handle one newline-delimited JSON-RPC 2.0 MCP message.
  !> Sets has_reply=.false. for JSON-RPC notifications (no "id").
  subroutine ft_mcp_handle_line(srv, line, reply, has_reply, model, kv, ws, registry, &
                                kv_pool, pool_state_id)
    type(ft_mcp_server_t), intent(in) :: srv
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: reply
    logical, intent(out) :: has_reply
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws
    type(ft_tool_registry_t), intent(in), optional :: registry
    type(ft_kv_pool_t), intent(inout), optional :: kv_pool
    character(len=64), intent(in), optional :: pool_state_id

    character(len=:), allocatable :: s, method, id_raw, tname, uri, doc_txt
    character(len=64) :: nbuf
    logical :: has_id, has_m, f_t, f_u, has_m_loaded, use_arg_reg
    type(ft_tool_registry_t) :: default_reg

    reply = ""
    has_reply = .false.
    s = trim(adjustl(line))
    do while (len(s) > 0)
      if (s(len(s):len(s)) == char(13) .or. s(len(s):len(s)) == char(10)) then
        s = trim(s(1:len(s) - 1))
      else
        exit
      end if
    end do
    if (len(s) == 0) return

    if (s(1:1) /= '{' .or. s(len(s):len(s)) /= '}') then
      reply = mcp_err_envelope("null", -32700, "Parse error: expected JSON object")
      has_reply = .true.
      return
    end if

    call extract_json_id(s, id_raw, has_id)
    call extract_json_str(s, "method", method, has_m, target_depth=1)
    if (.not. has_m) then
      if (has_id) then
        reply = mcp_err_envelope(id_raw, -32600, "Invalid Request: missing method")
        has_reply = .true.
      end if
      return
    end if

    ! Notifications (no id) require no reply per JSON-RPC 2.0
    if (.not. has_id .or. index(method, "notifications/") == 1) then
      has_reply = .false.
      return
    end if

    has_reply = .true.
    has_m_loaded = (srv%has_model .and. present(model) .and. present(kv) .and. present(ws))
    use_arg_reg = .false.
    if (present(registry)) use_arg_reg = registry%initialized

    select case (method)
    case ("initialize")
      block
        character(len=:), allocatable :: client_ver, neg_ver
        logical :: has_cv
        call extract_json_str(s, "protocolVersion", client_ver, has_cv)
        if (has_cv .and. len_trim(client_ver) > 0) then
          neg_ver = trim(client_ver)
        else
          neg_ver = MCP_PROTO_VER
        end if
        reply = mcp_ok_envelope(id_raw, &
          '{"protocolVersion":"' // ft_json_escape(neg_ver) // &
          '","capabilities":{"tools":{},"resources":{},"prompts":{}},' // &
          '"serverInfo":{"name":"fortransformer","version":"' // FT_VERSION // '"}}')
      end block

    case ("prompts/list")
      reply = mcp_ok_envelope(id_raw, '{"prompts":[' // &
        '{"name":"fortran_review","description":"Audit Fortran 2018 source for standard compliance and numerical rigor",' // &
        '"arguments":[{"name":"file","description":"Relative path to .f90 source","required":true}]},' // &
        '{"name":"scientific_verify","description":"Solve and verify a scientific equation using the exact real64 calculator",' // &
        '"arguments":[{"name":"question","description":"Scientific or mathematical question","required":true}]},' // &
        '{"name":"kg_query","description":"Answer a codebase question grounded in the CSR Fortran ontology graph",' // &
        '"arguments":[{"name":"entity","description":"Module, type, or subroutine name","required":true}]}' // &
        ']}')

    case ("prompts/get")
      block
        character(len=:), allocatable :: pname, parg
        logical :: has_pn, has_pa
        call extract_json_str(s, "name", pname, has_pn)
        if (.not. has_pn) then
          reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing prompt name")
        else if (pname == "fortran_review") then
          call extract_json_str(s, "file", parg, has_pa)
          if (.not. has_pa) parg = "src/fortransformer.f90"
          reply = mcp_ok_envelope(id_raw, '{"description":"Fortran 2018 review","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Audit ' // ft_json_escape(parg) // &
            ' for standard Fortran 2018 purity, zero C interop, array temporaries, and numerical stability."}}]}')
        else if (pname == "scientific_verify") then
          call extract_json_str(s, "question", parg, has_pa)
          if (.not. has_pa) parg = "sqrt(1957^2 + 2026^2)"
          reply = mcp_ok_envelope(id_raw, '{"description":"Scientific verification","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Use the exact IEEE 754 real64 calculator tool to solve and verify: ' // &
            ft_json_escape(parg) // '"}}]}')
        else if (pname == "kg_query") then
          call extract_json_str(s, "entity", parg, has_pa)
          if (.not. has_pa) parg = "ft_model"
          reply = mcp_ok_envelope(id_raw, '{"description":"Knowledge graph query","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Inspect the 2-hop CSR ontology neighborhood around entity: ' // &
            ft_json_escape(parg) // '"}}]}')
        else
          reply = mcp_err_envelope(id_raw, -32602, "Unknown prompt: " // pname)
        end if
      end block

    case ("ping")
      reply = mcp_ok_envelope(id_raw, "{}")

    case ("tools/list")
      if (use_arg_reg) then
        reply = mcp_ok_envelope(id_raw, ft_tools_mcp_list_json(registry))
      else if (srv%registry%initialized) then
        reply = mcp_ok_envelope(id_raw, ft_tools_mcp_list_json(srv%registry))
      else
        call ft_tool_registry_init(default_reg)
        reply = mcp_ok_envelope(id_raw, ft_tools_mcp_list_json(default_reg))
      end if

    case ("resources/list")
      reply = mcp_ok_envelope(id_raw, '{"resources":[' // &
        '{"uri":"fortransformer://doctor","name":"Runtime Diagnostics","mimeType":"text/plain"},' // &
        '{"uri":"fortransformer://model","name":"Active Model Metadata","mimeType":"application/json"}' // &
        ']}')

    case ("resources/read")
      call extract_json_str(s, "uri", uri, f_u)
      if (.not. f_u) then
        reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing uri")
      else if (uri == "fortransformer://doctor") then
        doc_txt = "compiler=" // ft_compiler_version_str() // "; f16_lut="
        if (ft_f16_lut_ready) then
          doc_txt = doc_txt // "ready"
        else
          doc_txt = doc_txt // "uninitialized"
        end if
        reply = mcp_ok_envelope(id_raw, '{"contents":[{"uri":"fortransformer://doctor",' // &
          '"mimeType":"text/plain","text":"' // ft_json_escape(doc_txt) // '"}]}')
      else if (uri == "fortransformer://model") then
        if (has_m_loaded) then
          write (nbuf, '(i0)') model%hp%n_layers
          doc_txt = '{"loaded":true,"name":"' // ft_json_escape(model%hp%name) // &
                    '","arch":"' // ft_json_escape(model%hp%arch) // &
                    '","layers":' // trim(nbuf) // '}'
        else
          doc_txt = '{"loaded":false}'
        end if
        reply = mcp_ok_envelope(id_raw, '{"contents":[{"uri":"fortransformer://model",' // &
          '"mimeType":"application/json","text":"' // ft_json_escape(doc_txt) // '"}]}')
      else
        reply = mcp_err_envelope(id_raw, -32602, "Unknown resource URI: " // uri)
      end if

    case ("tools/call")
      call extract_json_str(s, "name", tname, f_t, target_depth=2)
      if (.not. f_t) then
        reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing tool name")
        return
      end if
      if (use_arg_reg) then
        call dispatch_mcp_tool_call(srv, registry, id_raw, s, tname, has_m_loaded, reply, &
                                    model, kv, ws, kv_pool=kv_pool, pool_state_id=pool_state_id)
      else if (srv%registry%initialized) then
        call dispatch_mcp_tool_call(srv, srv%registry, id_raw, s, tname, has_m_loaded, reply, &
                                    model, kv, ws, kv_pool=kv_pool, pool_state_id=pool_state_id)
      else
        call ft_tool_registry_init(default_reg)
        call dispatch_mcp_tool_call(srv, default_reg, id_raw, s, tname, has_m_loaded, reply, &
                                    model, kv, ws, kv_pool=kv_pool, pool_state_id=pool_state_id)
      end if

    case default
      reply = mcp_err_envelope(id_raw, -32601, "Method not found: " // method)
    end select
  end subroutine ft_mcp_handle_line

  !> Read one unbounded line from input_unit in 4 KiB chunks up to max_bytes.
  subroutine read_stdio_line(line, max_bytes, eof, too_long)
    character(len=:), allocatable, intent(out) :: line
    integer, intent(in) :: max_bytes
    logical, intent(out) :: eof, too_long
    character(len=4096) :: chunk
    integer :: ios, sz

    line = ""
    eof = .false.
    too_long = .false.
    do
      sz = 0
      read (input_unit, '(a)', advance='no', size=sz, iostat=ios) chunk
      if (ios /= 0 .and. ios /= iostat_eor .and. ios /= iostat_end) then
        eof = .true.
        return
      end if
      if (sz > 0) then
        if (len(line) + sz <= max_bytes) then
          line = line // chunk(1:sz)
        else
          too_long = .true.
        end if
      end if
      if (ios == iostat_eor) then
        return
      else if (ios == iostat_end) then
        if (len(line) == 0) eof = .true.
        return
      end if
    end do
  end subroutine read_stdio_line

  !> Run the streaming stdio MCP JSON-RPC 2.0 loop until EOF on input_unit.
  subroutine ft_mcp_serve_stdio(srv, model, kv, ws, registry, kv_pool, pool_state_id)
    type(ft_mcp_server_t), intent(in) :: srv
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws
    type(ft_tool_registry_t), intent(in), optional :: registry
    type(ft_kv_pool_t), intent(inout), optional :: kv_pool
    character(len=64), intent(in), optional :: pool_state_id
    integer, parameter :: MCP_MAX_LINE_BYTES = 1048576
    character(len=:), allocatable :: line, reply
    logical :: has_reply, eof, too_long

    do
      call read_stdio_line(line, MCP_MAX_LINE_BYTES, eof, too_long)
      if (eof) exit
      if (too_long) then
        write (output_unit, '(a)') mcp_err_envelope("null", -32600, "Request exceeds 1 MiB limit")
        flush (output_unit)
        cycle
      end if
      if (present(model) .and. present(kv) .and. present(ws)) then
        call ft_mcp_handle_line(srv, line, reply, has_reply, model, kv, ws, registry=registry, &
                                kv_pool=kv_pool, pool_state_id=pool_state_id)
      else
        call ft_mcp_handle_line(srv, line, reply, has_reply, registry=registry)
      end if
      if (has_reply) then
        write (output_unit, '(a)') reply
        flush (output_unit)
      end if
    end do
  end subroutine ft_mcp_serve_stdio

end module ft_mcp
