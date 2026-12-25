// A small GPT, one token at a time. The host writes a program, then for each token gives
// its id and position; the core streams all logits and reports the largest one.
//
//   weight memory -> FIFO -> array -> sums -> requantiser -> post step -> memories
//                              ^                              (add, GELU, rotate)
//                              +-- vector buffer, or softmax weights
module gpt_core #(
    parameter int N          = 16,    // lanes, a power of two
    parameter int AW         = 12,    // activation bits
    parameter int CTX        = 64,    // tokens the key-value memory holds, a power of two
    parameter int KV_DEPTH   = 512,   // words of N bytes in each of the two memories
    parameter int VBUF_DEPTH = 512,
    parameter int XBUF_DEPTH = 64,
    parameter int PROG_DEPTH = 64,
    parameter int HEAD_DIM   = 32,
    localparam int POSW = $clog2(CTX),
    localparam int PCW = $clog2(PROG_DEPTH),
    localparam int TOKW = 13
) (
    input  logic                       clk,
    input  logic                       rst_n,
    // configuration, written before the first token
    input  logic                       prog_we,
    input  logic [PCW-1:0]             prog_addr,
    input  logic [gc_pkg::INSTR_W-1:0] prog_data,
    input  logic [31:0]                epsilon,
    input  logic                       prefetch,
    // one token
    input  logic                       start,
    input  logic [TOKW-1:0]            token,
    input  logic [POSW-1:0]            position,
    input  logic                       want_logits,
    output logic                       busy,
    output logic                       done,
    output logic                       logit_valid,
    output logic [TOKW-1:0]            logit_index,
    output logic signed [15:0]         logit_data,
    output logic [TOKW-1:0]            best_token,
    // weight memory: a burst request, then one word of N bytes per beat
    output logic                       req_valid,
    input  logic                       req_ready,
    output logic [19:0]                req_addr,
    output logic [19:0]                req_len,
    input  logic                       rsp_valid,
    output logic                       rsp_ready,
    input  logic [N*8-1:0]             rsp_data,
    // activity, for measurements only
    output logic                       stat_active,
    output logic [PCW-1:0]             stat_pc,
    output logic                       stat_array_busy,
    output logic                       stat_stall_memory,
    output logic                       stat_stall_drain
);
  localparam int ACCW = 32;
  localparam int LN = $clog2(N);
  localparam int KVW = $clog2(KV_DEPTH);
  localparam int VBW = $clog2(VBUF_DEPTH);
  localparam int XBW = $clog2(XBUF_DEPTH);
  localparam int LKT = POSW - LN;  // log2 of the words one key channel occupies
  localparam int TAGW = 13;

  // ---------------------------------------------------------------- token and program
  logic [TOKW-1:0] token_q;
  logic [POSW-1:0] pos;
  logic want_q, start_q;
  always_ff @(posedge clk) begin
    if (start) begin
      token_q <= token;
      pos <= position;
      want_q <= want_logits;
    end
    start_q <= rst_n && start;
  end

  logic [PCW-1:0] seq_pc, exec_pc, fetch_pc;
  logic issue, op_done, seq_busy;
  logic [gc_pkg::INSTR_W-1:0] seq_word;
  gc_pkg::instr_t next, ins;
  assign next = gc_pkg::instr_t'(seq_word);
  ram_1r1w #(.W(gc_pkg::INSTR_W), .DEPTH(PROG_DEPTH)) u_program (
      .clk, .we(prog_we), .waddr(prog_addr), .wdata(prog_data), .raddr(seq_pc), .rdata(seq_word)
  );
  sequencer #(.PCW(PCW)) u_sequencer (
      .clk, .rst_n, .start(start_q), .want_logits(want_q), .fetch_pc(seq_pc), .f_op(next.op),
      .issue, .active(stat_active), .exec_pc, .op_done, .busy(seq_busy), .done
  );
  assign busy = seq_busy || start_q;
  assign stat_pc = exec_pc;
  always_ff @(posedge clk) if (issue) ins <= next;

  // The prefetcher has its own copy of the four fields it reads.
  gc_pkg::instr_t prog_in;
  logic [54:0] fetch_word;
  assign prog_in = gc_pkg::instr_t'(prog_data);
  ram_1r1w #(.W(55), .DEPTH(PROG_DEPTH)) u_fetch_program (
      .clk, .we(prog_we), .waddr(prog_addr),
      .wdata({prog_in.op, prog_in.cols, prog_in.waddr, prog_in.wlen}),
      .raddr(fetch_pc), .rdata(fetch_word)
  );
  weight_fetch #(.N(N), .PCW(PCW), .TOKW(TOKW)) u_fetch (
      .clk, .rst_n, .start(start_q), .prefetch, .want_logits(want_q), .token(token_q),
      .exec_active(stat_active), .exec_pc, .pc(fetch_pc),
      .f_op(fetch_word[54-:4]), .f_cols(fetch_word[50-:11]),
      .f_waddr(fetch_word[39-:20]), .f_wlen(fetch_word[19:0]),
      .req_valid, .req_ready, .req_addr, .req_len
  );

  logic word_valid, word_pop;
  logic [N*8-1:0] word;
  stream_fifo #(.W(N * 8), .LOG2_DEPTH(2)) u_fifo (
      .clk, .rst_n, .in_valid(rsp_valid), .in_ready(rsp_ready), .in_data(rsp_data),
      .out_valid(word_valid), .out_ready(word_pop), .out_data(word)
  );

  // ---------------------------------------------------------------- loops
  logic run_fire, embed_fire, square_fire, scale_fire, param_we;
  logic first, last, last_tile, root_valid, drain_pending;
  logic [1:0] param_beat;
  logic [12:0] tile, index;
  feeder #(.N(N), .POSW(POSW)) u_feeder (
      .clk, .rst_n, .issue, .next, .position(pos), .fifo_valid(word_valid), .fifo_pop(word_pop),
      .root_valid, .drain_pending, .run_fire, .embed_fire, .square_fire, .scale_fire, .param_we,
      .param_beat, .first, .last, .last_tile, .tile, .index,
      .stall_memory(stat_stall_memory), .stall_drain(stat_stall_drain)
  );

  logic [N*16-1:0] param_mult;
  logic [N*6-1:0] param_shift;
  always_ff @(posedge clk) begin
    for (int l = 0; l < N; l++) begin
      if (param_we && param_beat == 2'd0) param_mult[l*16+:8] <= word[l*8+:8];
      if (param_we && param_beat == 2'd1) param_mult[l*16+8+:8] <= word[l*8+:8];
      if (param_we && param_beat == 2'd2) param_shift[l*6+:6] <= word[l*8+:6];
    end
  end

  // ---------------------------------------------------------------- memories
  logic is_embed, is_norm, is_mat, is_score, is_wsum, is_add;
  assign is_embed = ins.op == gc_pkg::OP_EMBED;
  assign is_norm = ins.op == gc_pkg::OP_NORM;
  assign is_mat = ins.op == gc_pkg::OP_MATMUL;
  assign is_score = ins.op == gc_pkg::OP_SCORE;
  assign is_wsum = ins.op == gc_pkg::OP_WSUM;
  assign is_add = is_mat && ins.post == gc_pkg::POST_ADD;

  logic fin_valid;
  logic [TAGW-1:0] fin_row;
  logic signed [15:0] fin_data;

  logic signed [15:0] vbuf_q, xbuf_q, sbuf_q;
  logic [TAGW-1:0] rq_row_out;
  logic vbuf_we, xbuf_we, sbuf_we, key_we, value_we;
  assign xbuf_we = fin_valid && (is_embed || is_add);
  assign sbuf_we = fin_valid && is_score;
  assign key_we = fin_valid && is_mat && ins.dst_sel == gc_pkg::DST_KEY;
  assign value_we = fin_valid && is_mat && ins.dst_sel == gc_pkg::DST_VALUE;
  assign vbuf_we = fin_valid
                   && (is_norm || is_wsum || (is_mat && !is_add && ins.dst_sel == gc_pkg::DST_VBUF));

  ram_1r1w #(.W(16), .DEPTH(VBUF_DEPTH)) u_vbuf (
      .clk, .we(vbuf_we), .waddr(VBW'(ins.dst + 12'(fin_row))), .wdata(fin_data),
      .raddr(VBW'(ins.src + 12'(index))), .rdata(vbuf_q)
  );
  ram_1r1w #(.W(16), .DEPTH(XBUF_DEPTH)) u_residual (
      .clk, .we(xbuf_we), .waddr(XBW'(fin_row)), .wdata(fin_data),
      .raddr(is_add ? XBW'(rq_row_out) : XBW'(index)), .rdata(xbuf_q)
  );
  ram_1r1w #(.W(16), .DEPTH(CTX)) u_scores (
      .clk, .we(sbuf_we), .waddr(POSW'(fin_row)), .wdata(fin_data),
      .raddr(POSW'(index)), .rdata(sbuf_q)
  );

  // Keys: a word holds one channel of N neighbouring positions.
  // Values: a word holds N neighbouring channels of one position.
  logic [KVW-1:0] key_raddr, value_raddr, value_ra1, value_ra2, value_ra3;
  logic [N*8-1:0] key_q, value_q;
  assign key_raddr = KVW'(ins.kvbase) + (KVW'(ins.head + 10'(index)) << LKT) + KVW'(tile);
  assign value_raddr = KVW'(ins.kvbase) + ((KVW'(ins.head >> LN) + KVW'(tile)) << POSW)
                       + KVW'(index);
  always_ff @(posedge clk) {value_ra1, value_ra2, value_ra3} <= {value_raddr, value_ra1, value_ra2};
  kv_mem #(.N(N), .DEPTH(KV_DEPTH)) u_keys (
      .clk, .we(key_we),
      .waddr(KVW'(ins.kvbase) + (KVW'(fin_row) << LKT) + KVW'(pos >> LN)), .wlane(LN'(pos)),
      .wdata(fin_data[7:0]), .raddr(key_raddr), .rdata(key_q)
  );
  kv_mem #(.N(N), .DEPTH(KV_DEPTH)) u_values (
      .clk, .we(value_we),
      .waddr(KVW'(ins.kvbase) + (KVW'(fin_row >> LN) << POSW) + KVW'(pos)), .wlane(LN'(fin_row)),
      .wdata(fin_data[7:0]), .raddr(value_ra3), .rdata(value_q)
  );

  // ---------------------------------------------------------------- array
  logic [4:1] f_valid, f_first, f_last;
  logic tile0_q;
  logic [N*8-1:0] word_q;
  logic [AW-1:0] soft_weight;
  logic recip_valid;
  logic [15:0] recip_mult;
  logic [5:0] recip_exp;
  always_ff @(posedge clk) begin
    word_q <= word;
    f_first <= {f_first[3:1], first};
    f_last <= {f_last[3:1], last};
    tile0_q <= tile == 0;
    f_valid <= rst_n ? {f_valid[3:1], run_fire} : 4'b0;
  end
  softmax_unit #(.AW(AW), .SUMW(20)) u_softmax (
      .clk, .rst_n, .clear(issue && next.op == gc_pkg::OP_SCORE), .score_valid(sbuf_we), .score(fin_data),
      .exp_valid(f_valid[1] && is_wsum), .exp_sum(tile0_q), .exp_last(f_last[1]),
      .exp_score(sbuf_q), .weight(soft_weight), .recip_valid, .recip_mult, .recip_exp
  );

  logic mac_valid, sums_valid;
  logic [N*8-1:0] mac_a;
  logic signed [AW-1:0] mac_b;
  logic [N*ACCW-1:0] sums;
  assign mac_valid = is_wsum ? f_valid[4] : f_valid[1];
  assign mac_a = is_wsum ? value_q : is_score ? key_q : word_q;
  assign mac_b = is_wsum ? soft_weight : vbuf_q[AW-1:0];
  assign stat_array_busy = mac_valid;
  mac_array #(.N(N), .AW(AW), .ACCW(ACCW)) u_array (
      .clk, .rst_n, .in_valid(mac_valid), .in_first(is_wsum ? f_first[4] : f_first[1]),
      .in_last(is_wsum ? f_last[4] : f_last[1]), .in_a(mac_a), .in_b(mac_b),
      .out_valid(sums_valid), .out_acc(sums)
  );

  // ---------------------------------------------------------------- drain
  // Reads the finished sums one lane per cycle into the single requantiser.
  localparam bit WIDE = N > HEAD_DIM;  // one word of the value memory spans several heads
  logic sums_ready, params_ready, drain_run;
  logic [LN-1:0] lane, lane_last;
  logic [TAGW-1-LN:0] drain_tile;
  assign drain_run = drain_pending && sums_ready
                     && (is_mat ? params_ready : is_wsum ? recip_valid : 1'b1);
  always_ff @(posedge clk) begin
    if (sums_valid) sums_ready <= 1'b1;
    if (param_we && param_beat == 2'd2 && is_mat) params_ready <= 1'b1;
    if (drain_run) begin
      lane <= lane + 1'b1;
      if (lane == lane_last) {drain_pending, sums_ready, params_ready} <= 3'b000;
    end
    if (run_fire && last) begin
      drain_pending <= 1'b1;
      drain_tile <= (TAGW-LN)'(is_wsum ? tile + 13'(ins.head >> LN) : tile);
      lane <= (is_wsum && WIDE) ? LN'(ins.head) : '0;
      if (is_wsum && WIDE) lane_last <= LN'(ins.head) + LN'(HEAD_DIM - 1);
      else if (is_mat && last_tile) lane_last <= LN'(ins.rows - 13'd1);
      else if (is_score && last_tile) lane_last <= LN'(pos);
      else lane_last <= '1;
    end
    if (!rst_n) {drain_pending, sums_ready, params_ready} <= 3'b000;
  end

  // ---------------------------------------------------------------- normalisation
  logic [4:0] root_exp;
  logic square_q, square_last_q, scale_q, nx_valid;
  logic [TAGW-1:0] scale_row, nx_row;
  logic signed [31:0] nx;
  always_ff @(posedge clk) begin
    square_last_q <= last;
    scale_row <= TAGW'(index);
    nx_row <= scale_row;
    {square_q, scale_q, nx_valid} <= rst_n ? {square_fire, scale_fire, scale_q} : 3'b000;
  end
  rms_unit u_rms (
      .clk, .rst_n, .clear(issue), .in_valid(square_q), .in_last(square_last_q),
      .in_data(xbuf_q), .epsilon, .out_valid(root_valid), .exponent(root_exp),
      .product(nx)
  );

  // ---------------------------------------------------------------- requantise
  logic rq_valid, rq_out_valid;
  logic signed [ACCW-1:0] rq_acc;
  logic [15:0] rq_mult;
  logic [5:0] rq_shift, lane_shift;
  logic [TAGW-1:0] rq_row;
  logic [LN-1:0] param_lane;
  logic signed [15:0] rq_data;
  assign param_lane = is_embed ? LN'(token_q) : is_norm ? LN'(nx_row) : lane;
  assign lane_shift = param_shift[param_lane*6+:6];
  always_ff @(posedge clk) begin
    rq_valid <= rst_n && (drain_run || embed_fire || nx_valid);
    if (is_embed) begin
      rq_acc <= ACCW'($signed(word[param_lane*8+:8]));
      rq_row <= TAGW'(index);
    end else if (is_norm) begin
      rq_acc <= nx;
      rq_row <= nx_row;
    end else begin
      rq_acc <= sums[lane*ACCW+:ACCW];
      rq_row <= {drain_tile, lane};
    end
    rq_mult <= is_wsum ? recip_mult : is_score ? ins.mult : param_mult[param_lane*16+:16];
    if (is_wsum) rq_shift <= 6'd16 + recip_exp - ins.shift2;
    else if (is_score) rq_shift <= ins.shift;
    else if (is_embed) rq_shift <= lane_shift + ins.shift2;
    else if (is_norm) rq_shift <= lane_shift + 6'(root_exp);
    else rq_shift <= lane_shift;
  end
  requant #(.AW(AW), .ACCW(ACCW), .TAGW(TAGW)) u_requant (
      .clk, .rst_n, .in_valid(rq_valid), .in_acc(rq_acc), .in_mult(rq_mult), .in_shift(rq_shift),
      .in_sat(ins.sat), .in_tag(rq_row), .out_valid(rq_out_valid), .out_data(rq_data),
      .out_tag(rq_row_out)
  );

  // ---------------------------------------------------------------- post step
  logic is_gelu, is_rope;
  assign is_gelu = is_mat && ins.post == gc_pkg::POST_GELU;
  assign is_rope = is_mat && ins.post == gc_pkg::POST_ROPE;

  logic add_valid;
  logic signed [15:0] add_data;
  logic [TAGW-1:0] add_row;
  logic signed [16:0] add_sum;
  assign add_sum = 17'(xbuf_q) + 17'(add_data);

  logic gelu_valid, rope_valid;
  logic signed [15:0] gelu_data, rope_data;
  logic [TAGW-1:0] gelu_row, rope_row;
  gelu_unit #(.AW(AW), .TAGW(TAGW)) u_gelu (
      .clk, .rst_n, .in_valid(rq_out_valid && is_gelu), .in_data(rq_data), .in_tag(rq_row_out),
      .out_shift(ins.shift2[2:0]), .out_valid(gelu_valid), .out_data(gelu_data), .out_tag(gelu_row)
  );
  rope_unit #(.AW(AW), .HD(HEAD_DIM), .POSW(POSW), .TAGW(TAGW)) u_rope (
      .clk, .rst_n, .in_valid(rq_out_valid && is_rope), .in_data(rq_data), .in_tag(rq_row_out),
      .position(pos), .to_byte(ins.dst_sel == gc_pkg::DST_KEY), .out_valid(rope_valid),
      .out_data(rope_data), .out_tag(rope_row)
  );

  always_ff @(posedge clk) begin
    add_valid <= rst_n && rq_out_valid && is_add;
    add_data  <= rq_data;
    add_row   <= rq_row_out;
    fin_valid <= rst_n && (add_valid || gelu_valid || rope_valid
                           || (rq_out_valid && !is_add && !is_gelu && !is_rope));
    if (is_add) begin
      fin_row <= add_row;
      if (add_sum > 17'sd32767) fin_data <= 16'sh7fff;
      else if (add_sum < -17'sd32768) fin_data <= 16'sh8000;
      else fin_data <= add_sum[15:0];
    end else if (is_gelu) {fin_row, fin_data} <= {gelu_row, gelu_data};
    else if (is_rope) {fin_row, fin_data} <= {rope_row, rope_data};
    else {fin_row, fin_data} <= {rq_row_out, rq_data};
  end

  // An instruction ends with its last write, so the next one can read every result.
  logic [12:0] writes_left;
  assign op_done = fin_valid && writes_left == 13'd1;
  always_ff @(posedge clk) begin
    if (issue) begin
      if (next.op == gc_pkg::OP_SCORE) writes_left <= 13'(pos) + 13'd1;
      else if (next.op == gc_pkg::OP_WSUM) writes_left <= 13'(next.cols);
      else writes_left <= next.rows;
    end else if (fin_valid) writes_left <= writes_left - 13'd1;
  end

  // ---------------------------------------------------------------- logits
  logic signed [15:0] best;
  assign logit_valid = fin_valid && is_mat && ins.dst_sel == gc_pkg::DST_LOGIT;
  assign logit_index = fin_row;
  assign logit_data = fin_data;
  always_ff @(posedge clk) begin
    if (logit_valid && (fin_row == 0 || fin_data > best)) begin
      best <= fin_data;
      best_token <= fin_row;
    end
  end

`ifndef SYNTHESIS
  // Checked on every simulated cycle. Each one, if broken, would corrupt data silently.
  always_ff @(posedge clk) begin
    if (rst_n) begin
      assert (!(sums_valid && sums_ready)) else $error("sums overwritten before they were read");
      assert (!(done && word_valid)) else $error("weight words left over after a token");
      assert (!(rq_valid && rq_shift > 6'd48)) else $error("requantiser shift out of range");
      assert (!(mac_valid && !is_wsum && vbuf_q != 16'(mac_b)))
      else $error("operand wider than AW bits");
    end
  end
`endif
endmodule
